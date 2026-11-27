"""Repository layer encapsulating SQLite read/write operations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from database.connection import DatabaseConnection

if TYPE_CHECKING:
    from agents.base import AgentRecommendation
    from forecasting.base import ForecastResult
    from risk_engine.models import WasteRiskAssessment


class ZeroWasteRepository:
    """Data access repository for forecasts, risk assessments, and agent actions."""

    def __init__(self, db: DatabaseConnection) -> None:
        self.db = db

    def save_forecasts(self, run_id: str, forecasts: Sequence[ForecastResult]) -> int:
        """Persist generated demand forecasts and return inserted row count."""
        raise NotImplementedError("Persisting demand forecasts is not implemented yet.")

    def save_risk_assessments(self, run_id: str, assessments: Sequence[WasteRiskAssessment]) -> int:
        """Persist batch waste risk assessments and return inserted row count."""
        raise NotImplementedError("Persisting risk assessments is not implemented yet.")

    def save_recommendations(self, run_id: str, recommendations: Sequence[AgentRecommendation]) -> int:
        """Persist agent action recommendations and return inserted row count."""
        raise NotImplementedError("Persisting agent recommendations is not implemented yet.")

    def fetch_recent_assessments(self, store_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Query recent batch spoilage risk assessments."""
        raise NotImplementedError("Querying risk assessments is not implemented yet.")

    def fetch_recent_recommendations(self, store_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        """Query recent agent recommendations."""
        raise NotImplementedError("Querying agent recommendations is not implemented yet.")
