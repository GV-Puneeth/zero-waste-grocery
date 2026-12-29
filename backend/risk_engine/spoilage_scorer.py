"""Batch-level spoilage risk calculation and alert generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import TYPE_CHECKING

from risk_engine.models import SpoilageAlert, WasteRiskAssessment
from risk_engine.thresholds import RiskThresholds

if TYPE_CHECKING:
    from data.schemas import InventoryBatch


class SpoilageScorer:
    """Computes waste risk scores by comparing shelf-life horizon vs. demand."""

    def __init__(self, thresholds: RiskThresholds | None = None) -> None:
        self.thresholds = thresholds or RiskThresholds()

    def assess_batch(
        self,
        batch: InventoryBatch,
        forecasted_demand_until_expiry: float,
        as_of_date: date,
    ) -> WasteRiskAssessment:
        """Score spoilage exposure and projected unsold stock for a single batch."""
        raise NotImplementedError("Batch spoilage scoring is not implemented yet.")

    def assess_inventory(
        self,
        batches: Sequence[InventoryBatch],
        demand_by_store_sku: Mapping[tuple[str, str], float],
        as_of_date: date,
    ) -> list[WasteRiskAssessment]:
        """Evaluate spoilage risk across all active perishable inventory batches."""
        raise NotImplementedError("Portfolio spoilage scoring is not implemented yet.")

    def generate_alerts(
        self,
        assessments: Sequence[WasteRiskAssessment],
    ) -> list[SpoilageAlert]:
        """Filter high-severity risk assessments into prioritized SpoilageAlerts."""
        raise NotImplementedError("Spoilage alert generation is not implemented yet.")
