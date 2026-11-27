"""Domain models for spoilage risk scoring and alerts."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class RiskLevel(str, Enum):
    """Discrete spoilage risk severity tiers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True)
class WasteRiskAssessment:
    """Batch-level waste exposure computed from inventory and forecasted demand."""

    batch_id: str
    sku_id: str
    store_id: str
    days_to_expiry: int
    quantity_on_hand: float
    forecasted_demand_until_expiry: float
    projected_unsold_units: float
    estimated_waste_cost: float
    risk_score: float
    risk_level: RiskLevel
    assessed_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class SpoilageAlert:
    """Actionable alert emitted when a batch crosses configured risk thresholds."""

    alert_id: str
    assessment: WasteRiskAssessment
    urgency_label: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
