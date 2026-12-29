"""Repository layer encapsulating SQLite read/write operations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from database.connection import DatabaseConnection
from database.db import (
    load_latest_agent_recommendations,
    load_latest_risk_assessments,
    save_agent_recommendations,
    update_recommendation_approval,
)

if TYPE_CHECKING:
    from agents.base import AgentRecommendation
    from forecasting.base import ForecastResult
    from risk_engine.models import WasteRiskAssessment


class ZeroWasteRepository:
    """Data access repository for forecasts, risk assessments, and human-supervised agent actions."""

    def __init__(self, db: DatabaseConnection) -> None:
        self.db = db

    def save_forecasts(self, run_id: str, forecasts: Sequence[ForecastResult]) -> int:
        """Persist generated demand forecasts and return inserted row count."""
        raise NotImplementedError("Use `database.db.save_7day_forecasts` for LightGBM quantile forecasts.")

    def save_risk_assessments(self, run_id: str, assessments: Sequence[WasteRiskAssessment]) -> int:
        """Persist batch waste risk assessments and return inserted row count."""
        raise NotImplementedError("Use `database.db.save_risk_assessments` for Phase 4 Monte Carlo assessments.")

    def save_recommendations(self, run_id: str, recommendations: Sequence[AgentRecommendation]) -> int:
        """Persist PENDING agent action recommendations and return inserted row count."""
        return save_agent_recommendations(self.db, run_id, recommendations)

    def fetch_recent_assessments(self, store_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Query recent Monte Carlo risk assessments."""
        df = load_latest_risk_assessments(self.db, store_id=store_id)
        if df.empty:
            return []
        return df.head(limit).to_dict(orient="records")

    def fetch_recent_recommendations(
        self,
        store_id: str | None = None,
        agent_role: str | None = None,
        approval_status: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Query latest agent recommendations with optional store/role/status filters."""
        df = load_latest_agent_recommendations(
            self.db,
            store_id=store_id,
            agent_role=agent_role,
            approval_status=approval_status,
        )
        if df.empty:
            return []
        return df.head(limit).to_dict(orient="records")

    def update_approval(
        self,
        recommendation_id: str,
        approval_status: str,
        approved_by: str = "Store Manager",
        review_notes: str = "",
    ) -> bool:
        """Update human review status on a recommendation without executing inventory mutations."""
        return update_recommendation_approval(
            self.db,
            recommendation_id=recommendation_id,
            approval_status=approval_status,
            approved_by=approved_by,
            review_notes=review_notes,
        )
