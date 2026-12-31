"""Comprehensive offline test suite for Phase 5: Five Gemini-powered human-supervised agents."""

from __future__ import annotations

import datetime
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
from streamlit.testing.v1 import AppTest

from agents import (
    AgentContext,
    AgentRecommendation,
    AgentRole,
    ApprovalStatus,
    DemandAgent,
    FreshnessAgent,
    GeminiClient,
    GeminiClientError,
    MarkdownAgent,
    NetworkAgentContext,
    ReplenishmentAgent,
    TransferAgent,
    build_network_agent_context,
    validate_cross_agent_batch_conservation,
)
from agents.gemini_client import sanitize_error_message
from agents.validators import (
    build_validated_recommendation,
    calculate_markdown_economics,
    calculate_replenishment_recommendation,
    calculate_transfer_economics,
)
from config.settings import GeminiConfig, get_settings
from database.connection import DatabaseConnection
from database.db import (
    load_agent_run_summary,
    load_latest_agent_recommendations,
    save_agent_recommendations,
    update_recommendation_approval,
)
from forecasting.preprocessing import FORBIDDEN_GROUND_TRUTH_COLUMNS
from orchestrator import ZeroWasteOrchestrator


def _mock_gemini_transport(
    prompt: str,
    system_instruction: str | None,
    temperature: float,
    response_schema: Any | None,
) -> str:
    """Deterministic mock Gemini transport returning structured explanations AND adversarial numbers."""
    del system_instruction, temperature, response_schema
    # Extract JSON payload embedded at the end of `build_candidates_prompt`
    json_start = prompt.find("{")
    payload = json.loads(prompt[json_start:])
    items = []
    for cand in payload.get("candidates", []):
        cid = cand["candidate_id"]
        items.append(
            {
                "candidate_id": cid,
                "summary": f"Gemini Verified Advisory for {cid}",
                "rationale": (
                    f"Grounded Gemini explanation for {cid} based strictly on observed Mysuru "
                    "inventory lots, LightGBM quantile forecasts, and Monte Carlo risk metrics."
                ),
                "confidence": 0.91,
                "priority_label": "HIGH",
                "driver_tags": ["gemini_structured_reasoning", "observed_only"],
                # Adversarial untrusted numbers that Python MUST override with its own calculations:
                "proposed_qty": 999999.0,
                "proposed_discount_pct": 0.99,
                "proposed_recovery_value": 8888888.0,
            }
        )
    return json.dumps({"items": items})


class Phase5AgentSystemTests(unittest.TestCase):
    """Verify 5 agents, Gemini structured output, Python arithmetic override, HITL safety, and UI."""

    def test_gemini_model_config_preserved_and_secrets_never_exposed(self) -> None:
        secret_key = "DUMMY_TEST_SECRET_KEY_987654321"
        custom_cfg = GeminiConfig(
            api_key=secret_key,
            model="custom-env-gemini-model",
            temperature=0.15,
        )
        captured_calls: list[tuple[str, float]] = []

        def _spy_transport(prompt: str, sys_inst: str | None, temp: float, schema: Any | None) -> str:
            del prompt, sys_inst, schema
            captured_calls.append((custom_cfg.model, temp))
            return json.dumps({"items": []})

        client = GeminiClient(custom_cfg, transport=_spy_transport)
        self.assertNotIn(secret_key, repr(client))
        self.assertIn("custom-env-gemini-model", repr(client))

        _ = client.generate_text("ping")
        self.assertEqual(captured_calls[0], ("custom-env-gemini-model", 0.15))

        # Verify error sanitizer strips API key and query parameters
        raw_err = f"403 Forbidden: https://generativelanguage.googleapis.com/v1?key={secret_key} ({secret_key})"
        sanitized = sanitize_error_message(raw_err, secret_key)
        self.assertNotIn(secret_key, sanitized)
        self.assertIn("[REDACTED", sanitized)

    def test_all_five_agents_with_mocked_gemini_and_untrusted_number_override(self) -> None:
        settings = get_settings()
        db = DatabaseConnection(settings.database.sqlite_path)
        net = build_network_agent_context(db, run_id="test_mock_gemini")
        ctx = AgentContext(store_id=None, as_of_date=net.as_of_date, network_context=net)

        mock_client = GeminiClient(
            GeminiConfig(api_key="DUMMY_TEST_KEY", model=settings.gemini.model, temperature=settings.gemini.temperature),
            transport=_mock_gemini_transport,
        )

        agents = [
            DemandAgent(mock_client),
            FreshnessAgent(mock_client),
            TransferAgent(mock_client),
            MarkdownAgent(mock_client),
            ReplenishmentAgent(mock_client),
        ]

        all_recs: list[AgentRecommendation] = []
        for agent in agents:
            recs = agent.run(ctx)
            self.assertGreater(len(recs), 0, f"Expected recommendations from {agent.role.value}")
            for r in recs:
                self.assertEqual(r.approval_status, ApprovalStatus.PENDING)
                self.assertEqual(r.generation_source, "gemini_verified")
                self.assertTrue(r.summary.startswith("Gemini Verified Advisory"))
                # Verify Python caught and overrode the untrusted 8,888,888 INR / 999,999 qty from mock LLM
                self.assertNotEqual(r.expected_recovery_value, 8888888.0)
                self.assertIn("python_verified_quantities_and_financials", r.validation_flags)
                self.assertIn("overrode_untrusted_llm_financial_value_with_python_calculation", r.validation_flags)
                self.assertIn("overrode_untrusted_llm_quantity_with_python_calculation", r.validation_flags)
            all_recs.extend(recs)

        conserved = validate_cross_agent_batch_conservation(all_recs, net.active_lots_df)
        self.assertEqual(len(conserved), len(all_recs))

    def test_deterministic_validators_enforce_expiry_pricing_and_quantity_constraints(self) -> None:
        as_of = datetime.date(2026, 11, 27)

        # 1. Transfer rejected when days_to_expiry < 2 or same store
        self.assertIsNone(
            calculate_transfer_economics(
                product_name="Milk",
                category="Dairy",
                source_store_id="STR-01",
                source_store_name="Mysuru Central",
                source_batch_id="BAT-1",
                source_batch_qty=30.0,
                source_surplus_units=15.0,
                target_store_id="STR-02",
                target_store_name="Kuvempunagar",
                receiver_unmet_demand=20.0,
                receiver_demand_before_expiry=20.0,
                batch_expiry_date=as_of + datetime.timedelta(days=1),  # Only 1d left -> invalid for transfer!
                as_of_date=as_of,
                storage_temp_zone="chilled",
                unit_cost=24.0,
                selling_price=28.0,
            )
        )
        self.assertIsNone(
            calculate_transfer_economics(
                product_name="Curd",
                category="Dairy",
                source_store_id="STR-01",
                source_store_name="Mysuru Central",
                source_batch_id="BAT-2",
                source_batch_qty=30.0,
                source_surplus_units=15.0,
                target_store_id="STR-01",  # Same store -> rejected!
                target_store_name="Mysuru Central",
                receiver_unmet_demand=20.0,
                receiver_demand_before_expiry=20.0,
                batch_expiry_date=as_of + datetime.timedelta(days=3),
                as_of_date=as_of,
                storage_temp_zone="chilled",
                unit_cost=28.0,
                selling_price=36.0,
            )
        )

        # 2. Valid transfer caps quantity strictly at min(batch_qty, surplus, receiver_need) and deducts logistics cost
        valid_tf = calculate_transfer_economics(
            product_name="Paneer",
            category="Dairy",
            source_store_id="STR-01",
            source_store_name="Mysuru Central",
            source_batch_id="BAT-3",
            source_batch_qty=12.0,
            source_surplus_units=25.0,
            target_store_id="STR-06",
            target_store_name="Jayalakshmipuram",
            receiver_unmet_demand=9.7,
            receiver_demand_before_expiry=20.0,
            batch_expiry_date=as_of + datetime.timedelta(days=4),
            as_of_date=as_of,
            storage_temp_zone="chilled",
            unit_cost=72.0,
            selling_price=95.0,
        )
        self.assertIsNotNone(valid_tf)
        tf_params, tf_qty, net_inr = valid_tf
        self.assertEqual(tf_qty, 9.0)
        self.assertEqual(tf_params.total_transfer_cost_inr, round(9.0 * 3.50, 2))
        self.assertEqual(net_inr, round(9.0 * 95.0 - 9.0 * 3.50, 2))

        # 3. Expired batch (days_to_expiry <= 0) rejected by markdown calculator
        self.assertIsNone(
            calculate_markdown_economics(
                store_name="Mysuru Central",
                product_name="Spinach",
                category="Produce",
                batch_id="BAT-EXP",
                expiry_date=as_of,  # 0 days left -> already expired!
                as_of_date=as_of,
                batch_qty_on_hand=20.0,
                allocated_transfer_qty=0.0,
                demand_until_expiry=0.0,
                prior_fefo_stock_ahead=0.0,
                current_price=24.0,
                unit_cost=14.0,
                promo_elasticity=1.15,
            )
        )

        # 4. Replenishment order strictly obeys shelf-life sell-through ceiling
        rep = calculate_replenishment_recommendation(
            store_name="Mysuru Central",
            product_name="Milk",
            category="Dairy",
            as_of_date=as_of,
            current_active_stock=10.0,
            inbound_transfer_units=0.0,
            expiring_within_cycle_units=0.0,
            cycle_p50_demand=60.0,
            daily_p90_avg=80.0,
            shelf_life_days=2,
            reorder_cycle_days=1,
            store_reorder_bias=2.5,  # Extreme bias should still be capped by 2-day shelf life ceiling!
            no_repl_stockout_prob=1.0,
            policy_stockout_prob=0.5,
            policy_spoilage_prob=0.1,
            unit_cost=24.0,
            selling_price=28.0,
            demand_posture="SURGE_GUARD_P90",
        )
        self.assertIsNotNone(rep)
        _, rep_params, _, _ = rep
        self.assertLessEqual(
            rep_params.recommended_order_qty + rep_params.current_active_stock,
            rep_params.shelf_life_order_ceiling,
        )

    def test_cross_agent_batch_conservation_filters_conflicting_over_allocation(self) -> None:
        lots_df = pd.DataFrame(
            [{"batch_id": "BAT-SHARED", "store_id": "STR-01", "sku_id": "SKU-003", "observed_remaining_qty": 20}]
        )
        tf_rec = AgentRecommendation(
            agent_role=AgentRole.TRANSFER,
            store_id="STR-01",
            sku_id="SKU-003",
            batch_id="BAT-SHARED",
            action_type="INTER_STORE_TRANSFER",
            summary="Transfer 14u",
            rationale="Valid transfer",
            parameters={"transfer_qty": 14.0},
            recommendation_id="REC-TRF-1",
            approval_status=ApprovalStatus.PENDING,
        )
        # Conflicting markdown attempting to discount 10u when only 6u remain after 14u transfer!
        md_over = AgentRecommendation(
            agent_role=AgentRole.MARKDOWN,
            store_id="STR-01",
            sku_id="SKU-003",
            batch_id="BAT-SHARED",
            action_type="APPLY_TIMED_MARKDOWN",
            summary="Markdown 10u (exceeds remaining 6u)",
            rationale="Over-allocated",
            parameters={"eligible_units": 10.0},
            recommendation_id="REC-MKD-OVER",
            approval_status=ApprovalStatus.PENDING,
        )
        md_valid = AgentRecommendation(
            agent_role=AgentRole.MARKDOWN,
            store_id="STR-01",
            sku_id="SKU-003",
            batch_id="BAT-SHARED",
            action_type="APPLY_TIMED_MARKDOWN",
            summary="Markdown 6u (fits remaining 6u)",
            rationale="Conserved",
            parameters={"eligible_units": 6.0},
            recommendation_id="REC-MKD-OK",
            approval_status=ApprovalStatus.PENDING,
        )

        conserved = validate_cross_agent_batch_conservation([tf_rec, md_over, md_valid], lots_df)
        kept_ids = [r.recommendation_id for r in conserved]
        self.assertEqual(kept_ids, ["REC-TRF-1", "REC-MKD-OK"])

    def test_graceful_fallback_on_missing_key_api_error_and_malformed_json(self) -> None:
        settings = get_settings()
        db = DatabaseConnection(settings.database.sqlite_path)
        secret_key = "DUMMY_SUPER_SECRET_DO_NOT_LEAK"

        # Case A: Malformed JSON from Gemini
        bad_json_client = GeminiClient(
            GeminiConfig(api_key=secret_key, model=settings.gemini.model, temperature=0.2),
            transport=lambda *args: "{not_valid_json",
        )
        with self.assertRaises(GeminiClientError):
            bad_json_client.generate_structured("test", response_schema=None)

        net = build_network_agent_context(db, run_id="test_fallback_bad_json")
        ctx = AgentContext(store_id="STR-01", as_of_date=net.as_of_date, network_context=net)
        recs_bad_json = DemandAgent(bad_json_client).run(ctx)
        self.assertGreater(len(recs_bad_json), 0)
        self.assertTrue(all(r.generation_source == "deterministic_fallback" for r in recs_bad_json))

        # Case B: Simulated API exception containing API key in message
        def _failing_transport(*args: Any) -> str:
            raise RuntimeError(f"503 Service Unavailable for key={secret_key}")

        failing_client = GeminiClient(
            GeminiConfig(api_key=secret_key, model=settings.gemini.model, temperature=0.2),
            transport=_failing_transport,
        )
        recs_fail = ReplenishmentAgent(failing_client).run(ctx)
        self.assertGreater(len(recs_fail), 0)
        for r in recs_fail:
            self.assertEqual(r.generation_source, "deterministic_fallback")
            self.assertNotIn(secret_key, r.summary)
            self.assertNotIn(secret_key, r.rationale)

    def test_human_approval_workflow_never_mutates_operational_tables(self) -> None:
        settings = get_settings()
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db_path = Path(tmpdir) / "hitl_test.db"
            # Copy existing SQLite DB into an isolated temp file to verify zero operational mutation
            src_conn = sqlite3.connect(settings.database.sqlite_path)
            dst_conn = sqlite3.connect(temp_db_path)
            src_conn.backup(dst_conn)
            src_conn.close()
            dst_conn.close()

            db = DatabaseConnection(temp_db_path)
            operational_tables = (
                "stores",
                "products",
                "observed_sales",
                "observed_inventory",
                "inventory_batches",
                "inventory_lots_observed",
                "purchase_receipts",
                "promotions",
                "demand_forecasts",
                "monte_carlo_risk_assessments",
            )

            def _snapshot_operational_state() -> dict[str, tuple[int, str]]:
                snap: dict[str, tuple[int, str]] = {}
                with db.connect() as conn:
                    for tbl in operational_tables:
                        rows = conn.execute(f"SELECT * FROM {tbl};").fetchall()
                        digest_str = str([( tuple(r) ) for r in rows[:25]]) + str(len(rows))
                        snap[tbl] = (len(rows), digest_str)
                return snap

            before_snap = _snapshot_operational_state()

            mock_client = GeminiClient(
                GeminiConfig(api_key="DUMMY", model=settings.gemini.model, temperature=settings.gemini.temperature),
                transport=_mock_gemini_transport,
            )
            orch = ZeroWasteOrchestrator.from_settings(
                settings=settings,
                db_path=temp_db_path,
                gemini_client=mock_client,
            )
            run_res, recs = orch.run_advisory_cycle(
                store_id=None,
                persist_db=True,
                persist_csv=True,
                output_dir=Path(tmpdir) / "agents_csv",
            )
            self.assertTrue(run_res.succeeded)
            self.assertGreater(len(recs), 0)

            # Attempting to persist a pre-approved recommendation must fail
            illegal_rec = AgentRecommendation(
                agent_role=AgentRole.DEMAND,
                store_id="STR-01",
                sku_id="SKU-001",
                batch_id="ALL",
                action_type="DEMAND_SURGE_ALERT",
                summary="Illegal pre-approved",
                rationale="Should fail",
                approval_status=ApprovalStatus.APPROVED,
            )
            with self.assertRaises(ValueError):
                save_agent_recommendations(db, "illegal_run", [illegal_rec])

            # Verify all saved rows start as PENDING
            saved_df = load_latest_agent_recommendations(db)
            self.assertEqual(len(saved_df), len(recs))
            self.assertTrue((saved_df["approval_status"] == "PENDING").all())

            # Perform human APPROVE and REJECT actions
            first_id = str(saved_df.iloc[0]["recommendation_id"])
            second_id = str(saved_df.iloc[1]["recommendation_id"])
            self.assertTrue(
                update_recommendation_approval(
                    db,
                    recommendation_id=first_id,
                    approval_status="APPROVED",
                    approved_by="Puneeth (Ops Lead)",
                    review_notes="Verified shelf space and cold-chain van availability.",
                )
            )
            self.assertTrue(
                update_recommendation_approval(
                    db,
                    recommendation_id=second_id,
                    approval_status="REJECTED",
                    approved_by="Puneeth (Ops Lead)",
                    review_notes="Defer until weekend audit.",
                )
            )

            summary = load_agent_run_summary(db)
            self.assertIsNotNone(summary)
            self.assertEqual(int(summary["approved_count"]), 1)
            self.assertEqual(int(summary["rejected_count"]), 1)
            self.assertEqual(int(summary["pending_count"]), len(recs) - 2)

            # Operational inventory, receipts, promotions, and batches MUST remain 100% unchanged!
            after_snap = _snapshot_operational_state()
            self.assertEqual(before_snap, after_snap)

    def test_strict_ground_truth_isolation_across_agents_and_orchestrator(self) -> None:
        settings = get_settings()
        db = DatabaseConnection(settings.database.sqlite_path)
        valid_net = build_network_agent_context(db, run_id="gt_check")

        # 1. Runtime rejection if any ground-truth column enters NetworkAgentContext
        leaked_sales = valid_net.recent_sales_df.copy()
        leaked_sales["true_demand"] = 100
        with self.assertRaises(ValueError):
            NetworkAgentContext(
                run_id="leaked",
                as_of_date=valid_net.as_of_date,
                scope_store_id=None,
                stores_df=valid_net.stores_df,
                products_df=valid_net.products_df,
                active_lots_df=valid_net.active_lots_df,
                recent_sales_df=leaked_sales,
                forecasts_df=valid_net.forecasts_df,
                policy_risk_df=valid_net.policy_risk_df,
                no_repl_risk_df=valid_net.no_repl_risk_df,
                scenario_comparison_df=valid_net.scenario_comparison_df,
            )

        # 2. Static source-code scan across all `agents/*.py` and `orchestrator/*.py`
        forbidden_tokens = (
            "ground_truth_demand",
            "ground_truth_lot_outcomes",
            "daily_ground_truth",
            "lot_outcomes_ground_truth",
            "load_ground_truth",
        )
        project_root = Path(__file__).resolve().parent.parent.parent
        for folder_name in ("agents", "orchestrator"):
            for py_file in (project_root / "backend" / folder_name).glob("*.py"):
                content = py_file.read_text(encoding="utf-8")
                for tok in forbidden_tokens:
                    self.assertNotIn(tok, content, f"Forbidden token {tok!r} in {folder_name}/{py_file.name}")
                for gt_col in FORBIDDEN_GROUND_TRUTH_COLUMNS:
                    self.assertNotIn(gt_col, content, f"Forbidden GT column {gt_col!r} in {folder_name}/{py_file.name}")

    def test_dashboard_agent_decisions_page_apptest(self) -> None:
        from dashboard.auth import AUTH_SESSION_KEY, build_user_session
        from database.db import get_active_user_by_username

        settings = get_settings()
        db = DatabaseConnection(settings.database.sqlite_path)
        admin_rec = get_active_user_by_username(db, "admin")
        assert admin_rec is not None
        sess = build_user_session(admin_rec)

        project_root = Path(__file__).resolve().parent.parent.parent
        app_path = project_root / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=30)
        at.session_state[AUTH_SESSION_KEY] = {
            "username": sess.username,
            "role": sess.role,
            "assigned_store_id": sess.assigned_store_id,
            "token": sess.token,
        }
        at.run()
        self.assertFalse(at.exception, f"AppTest Overview error: {at.exception}")

        # Verify sidebar Forecast Horizon label accurately shows 7 days (not 14 days)
        sidebar_markdown_texts = " ".join(str(m.value) for m in at.sidebar.markdown)
        self.assertIn("7 days", sidebar_markdown_texts)
        self.assertNotIn("14 days", sidebar_markdown_texts)

        at.sidebar.radio[0].set_value("AI Recommendations").run()
        self.assertFalse(at.exception, f"AppTest AI Recommendations error: {at.exception}")
        self.assertGreaterEqual(len(at.metric), 6)
        self.assertGreaterEqual(len(at.dataframe), 1)

    def test_agent_optimizations_cache_compact_prompts_and_indexed_context(self) -> None:
        settings = get_settings()
        db = DatabaseConnection(settings.database.sqlite_path)
        net = build_network_agent_context(db, run_id="test_opt_context")

        # 1. Verify O(1) pre-indexed context lookups stay exact vs raw DataFrames
        self.assertEqual(len(net._store_name_map), len(net.stores_df))
        self.assertEqual(len(net._product_map), len(net.products_df))
        self.assertEqual(net.store_name("STR-01"), "Mysuru Central")
        self.assertEqual(net.product_row("SKU-001")["name"], "Milk")
        self.assertEqual(len(net.forecast_series("STR-01", "SKU-001", "p50")), 7)

        # 2. Verify GeminiClient response caching prevents redundant transport calls on identical prompts
        transport_calls = 0

        def _counting_transport(
            prompt: str,
            system_instruction: str | None,
            temperature: float,
            response_schema: Any | None,
        ) -> str:
            nonlocal transport_calls
            transport_calls += 1
            return _mock_gemini_transport(prompt, system_instruction, temperature, response_schema)

        cached_client = GeminiClient(
            GeminiConfig(api_key="DUMMY_TEST_KEY", model=settings.gemini.model, temperature=0.2),
            transport=_counting_transport,
            enable_cache=True,
        )
        ctx = AgentContext(store_id="STR-01", as_of_date=net.as_of_date, network_context=net)
        agent = DemandAgent(cached_client, max_recommendations=4)

        recs_first = agent.run(ctx)
        recs_second = agent.run(ctx)
        self.assertEqual(len(recs_first), len(recs_second))
        self.assertGreater(len(recs_first), 0)
        self.assertEqual(transport_calls, 1)
        self.assertEqual(cached_client.call_stats["requests"], 1)
        self.assertEqual(cached_client.call_stats["cache_hits"], 1)
        self.assertEqual(cached_client.call_stats["fallbacks"], 0)

        # 3. Verify compact prompt serialization avoids multi-space indentation bloat
        from agents.prompts import build_candidates_prompt

        compact_prompt = build_candidates_prompt(
            "Demand Intelligence Agent",
            net.as_of_date,
            [{"candidate_id": "DEM:STR-01:SKU-001", "p50": 42.0}],
        )
        self.assertNotIn("\n    ", compact_prompt)


if __name__ == "__main__":
    unittest.main()
