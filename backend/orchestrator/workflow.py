"""End-to-end multi-agent orchestrator coordinating observed telemetry, Gemini reasoning, and storage.

Human-in-the-Loop Guarantee
---------------------------
`ZeroWasteOrchestrator` executes the 5 specialized agents sequentially:
  1. DemandAgent
  2. FreshnessAgent
  3. TransferAgent
  4. MarkdownAgent
  5. ReplenishmentAgent

Followed by deterministic cross-agent batch conservation validation and SQLite
persistence with `ApprovalStatus.PENDING`. Operational inventory tables are
strictly read-only and never mutated by orchestration.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from agents.base import AgentContext, AgentRecommendation, BaseAgent
from agents.context_builder import NetworkAgentContext, build_network_agent_context
from agents.demand_agent import DemandAgent
from agents.freshness_agent import FreshnessAgent
from agents.gemini_client import GeminiClient, sanitize_error_message
from agents.markdown_agent import MarkdownAgent
from agents.replenishment_agent import ReplenishmentAgent
from agents.transfer_agent import TransferAgent
from agents.validators import validate_cross_agent_batch_conservation
from config.settings import Settings, get_settings
from data.loader import BaseDataLoader, CSVDataLoader
from database.connection import DatabaseConnection
from database.db import get_database
from database.repository import ZeroWasteRepository
from evaluation.evaluator import EvaluationRunner
from forecasting.pipeline import ForecastPipeline
from orchestrator.state import PipelineRunResult, WorkflowState, WorkflowStep
from risk_engine.pipeline import run_monte_carlo_scenario_comparison
from risk_engine.spoilage_scorer import SpoilageScorer

logger = logging.getLogger(__name__)


def build_default_five_agents(gemini_client: GeminiClient) -> list[BaseAgent]:
    """Instantiate the five specialized Phase 5 agents in canonical execution order."""
    return [
        DemandAgent(gemini_client),
        FreshnessAgent(gemini_client),
        TransferAgent(gemini_client),
        MarkdownAgent(gemini_client),
        ReplenishmentAgent(gemini_client),
    ]


class ZeroWasteOrchestrator:
    """Coordinates the Zero-Waste Grocery five-agent advisory and persistence workflow."""

    def __init__(
        self,
        data_loader: BaseDataLoader | None = None,
        forecast_pipeline: ForecastPipeline | None = None,
        spoilage_scorer: SpoilageScorer | None = None,
        agents: Sequence[BaseAgent] | None = None,
        repository: ZeroWasteRepository | None = None,
        evaluator: EvaluationRunner | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        db = repository.db if repository is not None else get_database(self.settings.database.sqlite_path)
        self.repository = repository or ZeroWasteRepository(db)
        self.data_loader = data_loader or CSVDataLoader(
            self.settings.paths.project_root / "backend" / "data" / "generated"
        )
        self.forecast_pipeline = forecast_pipeline
        self.spoilage_scorer = spoilage_scorer or SpoilageScorer()
        if agents is not None:
            self.agents = list(agents)
        else:
            self.agents = build_default_five_agents(GeminiClient(self.settings.gemini))
        self.evaluator = evaluator

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        db_path: Path | None = None,
        gemini_client: GeminiClient | None = None,
    ) -> ZeroWasteOrchestrator:
        """Construct a ready-to-run 5-agent orchestrator from application settings."""
        cfg = settings or get_settings()
        db = DatabaseConnection(db_path) if db_path is not None else get_database(cfg.database.sqlite_path)
        client = gemini_client or GeminiClient(cfg.gemini)
        return cls(
            agents=build_default_five_agents(client),
            repository=ZeroWasteRepository(db),
            settings=cfg,
        )

    def run_advisory_cycle(
        self,
        store_id: str | None = None,
        persist_db: bool = True,
        persist_csv: bool = True,
        output_dir: Path | None = None,
    ) -> tuple[PipelineRunResult, list[AgentRecommendation]]:
        """Execute the 5 specialized agents, enforce cross-agent bounds, and persist PENDING advisories."""
        now_utc = datetime.now(timezone.utc)
        run_id = f"agt_{now_utc.strftime('%Y%m%dT%H%M%SZ')}"
        scope_label = store_id or "ALL_MYSURU_STORES"

        net_ctx = build_network_agent_context(
            db=self.repository.db,
            run_id=run_id,
            store_id=store_id,
        )
        # Ensure Phase 4 risk assessments exist if running against a freshly forecast DB
        if net_ctx.policy_risk_df.empty and not net_ctx.forecasts_df.empty:
            run_monte_carlo_scenario_comparison(
                db_path=self.repository.db.db_path,
                n_simulations=500,
                seed=self.settings.forecast.random_seed,
                persist_db=True,
                persist_csv=False,
            )
            net_ctx = build_network_agent_context(
                db=self.repository.db,
                run_id=run_id,
                store_id=store_id,
            )

        state = WorkflowState(
            run_id=run_id,
            store_id=scope_label,
            as_of_date=net_ctx.as_of_date,
            current_step=WorkflowStep.RUN_AGENTS,
        )

        self._run_agents_step(state, net_ctx=net_ctx, scope_store_id=store_id)

        state.current_step = WorkflowStep.PERSIST_RESULTS
        if persist_db and state.recommendations:
            self._persist_outputs(state)

        if persist_csv and state.recommendations:
            agents_dir = Path(output_dir) if output_dir is not None else (self.settings.paths.storage_dir / "agents")
            agents_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([r.to_dict() for r in state.recommendations]).to_csv(
                agents_dir / "latest_agent_recommendations.csv",
                index=False,
            )

        role_counts: dict[str, int] = {}
        gemini_count = 0
        for rec in state.recommendations:
            role_counts[rec.agent_role.value] = role_counts.get(rec.agent_role.value, 0) + 1
            if rec.generation_source == "gemini_verified":
                gemini_count += 1

        gen_mode = (
            "gemini_verified"
            if (state.recommendations and gemini_count == len(state.recommendations))
            else ("hybrid_gemini_and_fallback" if gemini_count > 0 else "deterministic_fallback")
        )

        result = PipelineRunResult(
            run_id=run_id,
            store_id=scope_label,
            as_of_date=net_ctx.as_of_date,
            forecast_count=len(net_ctx.forecasts_df),
            assessment_count=len(net_ctx.policy_risk_df),
            alert_count=len(net_ctx.freshness_triage),
            recommendation_count=len(state.recommendations),
            succeeded=(len(state.errors) == 0),
            errors=tuple(state.errors),
            role_counts=role_counts,
            generation_mode=gen_mode,
        )
        return result, state.recommendations

    def run_daily_cycle(
        self,
        store_id: str | None = None,
        as_of_date: date | None = None,
        horizon_days: int = 7,
    ) -> PipelineRunResult:
        """Execute daily advisory workflow and return `PipelineRunResult`."""
        del as_of_date, horizon_days
        normalized_store = None if store_id in (None, "", "ALL", "ALL_MYSURU_STORES") else store_id
        result, _ = self.run_advisory_cycle(store_id=normalized_store, persist_db=True, persist_csv=True)
        return result

    def _run_agents_step(
        self,
        state: WorkflowState,
        net_ctx: NetworkAgentContext | None = None,
        scope_store_id: str | None = None,
    ) -> None:
        """Invoke configured agents sequentially and apply deterministic cross-agent conservation."""
        net = net_ctx or build_network_agent_context(
            db=self.repository.db,
            run_id=state.run_id,
            store_id=scope_store_id,
        )
        ctx = AgentContext(
            store_id=scope_store_id,
            as_of_date=net.as_of_date,
            network_context=net,
        )

        collected: list[AgentRecommendation] = []
        for agent in self.agents:
            try:
                agent_recs = agent.run(ctx)
                collected.extend(agent_recs)
            except Exception as exc:
                api_key = getattr(getattr(agent, "gemini_client", None), "config", None)
                key_str = api_key.api_key if api_key is not None else ""
                safe_err = sanitize_error_message(str(exc), key_str)
                logger.error("Agent %s failed safely: %s", agent.role.value, safe_err)
                state.errors.append(f"{agent.role.value}: {safe_err}")

        state.recommendations = validate_cross_agent_batch_conservation(collected, net.active_lots_df)

    def _persist_outputs(self, state: WorkflowState) -> None:
        """Persist validated PENDING recommendations into SQLite via repository."""
        if state.recommendations:
            self.repository.save_recommendations(state.run_id, state.recommendations)


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    orchestrator = ZeroWasteOrchestrator.from_settings()
    run_result, recs = orchestrator.run_advisory_cycle(store_id=None, persist_db=True, persist_csv=True)
    print("=" * 78)
    print("Zero-Waste Grocery — Phase 5: Five-Agent Human-Supervised Advisory Run")
    print("=" * 78)
    print(f"Run ID: {run_result.run_id} | Mode: {run_result.generation_mode} | As-of: {run_result.as_of_date}")
    print(f"Total PENDING Recommendations: {run_result.recommendation_count} | Role Breakdown: {run_result.role_counts}")
    total_waste = sum(r.expected_waste_reduction_units for r in recs)
    total_inr = sum(r.expected_recovery_value for r in recs)
    print(f"Expected Waste Reduction: {total_waste:,.1f} units | Expected Net Recovery: ₹{total_inr:,.2f}")
    sys.exit(0 if run_result.succeeded else 1)
