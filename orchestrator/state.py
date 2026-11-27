"""State models tracking end-to-end Zero-Waste Grocery pipeline executions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum

from agents.base import AgentRecommendation
from forecasting.base import ForecastResult
from risk_engine.models import SpoilageAlert, WasteRiskAssessment


class WorkflowStep(str, Enum):
    """Ordered stages executed in a Zero-Waste Grocery cycle."""

    INGEST_DATA = "ingest_data"
    FORECAST_DEMAND = "forecast_demand"
    SCORE_RISK = "score_risk"
    RUN_AGENTS = "run_agents"
    PERSIST_RESULTS = "persist_results"
    EVALUATE = "evaluate"


@dataclass
class WorkflowState:
    """Mutable intermediate execution state passed across pipeline stages."""

    run_id: str
    store_id: str
    as_of_date: date
    current_step: WorkflowStep = WorkflowStep.INGEST_DATA
    forecasts: list[ForecastResult] = field(default_factory=list)
    risk_assessments: list[WasteRiskAssessment] = field(default_factory=list)
    alerts: list[SpoilageAlert] = field(default_factory=list)
    recommendations: list[AgentRecommendation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class PipelineRunResult:
    """Immutable summary produced after a full orchestrator execution."""

    run_id: str
    store_id: str
    as_of_date: date
    forecast_count: int
    assessment_count: int
    alert_count: int
    recommendation_count: int
    succeeded: bool
    completed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    errors: tuple[str, ...] = ()
    role_counts: dict[str, int] = field(default_factory=dict)
    generation_mode: str = "deterministic_fallback"
