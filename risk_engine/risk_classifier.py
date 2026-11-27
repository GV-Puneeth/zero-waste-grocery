"""Risk category classification for Monte Carlo simulation outputs.

GREEN/YELLOW/ORANGE/RED classification based on configurable probability thresholds.
Maps to the existing RiskLevel enum: GREEN=LOW, YELLOW=MEDIUM, ORANGE=HIGH, RED=CRITICAL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum


class RiskCategory(str, Enum):
    """Monte Carlo risk colour categories for the Spoilage Risk dashboard."""

    GREEN = "GREEN"    # Low risk — both stockout and spoilage probabilities are low
    YELLOW = "YELLOW"  # Moderate risk — attention warranted
    ORANGE = "ORANGE"  # Elevated risk — action recommended
    RED = "RED"        # Critical risk — immediate action required

    @property
    def emoji(self) -> str:
        """Return a coloured emoji indicator for dashboard display."""
        return {"GREEN": "🟢", "YELLOW": "🟡", "ORANGE": "🟠", "RED": "🔴"}[self.value]

    @property
    def risk_level_str(self) -> str:
        """Map to the existing RiskLevel string values."""
        return {
            "GREEN": "low",
            "YELLOW": "medium",
            "ORANGE": "high",
            "RED": "critical",
        }[self.value]


@dataclass(frozen=True)
class MCRiskThresholds:
    """Configurable probability thresholds for GREEN/YELLOW/ORANGE/RED classification.

    Classification logic (evaluated in order; first matching rule wins):
    - GREEN  : stockout_prob < green_max AND spoilage_prob < green_max
    - YELLOW : stockout_prob < yellow_max AND spoilage_prob < yellow_max
    - ORANGE : stockout_prob < orange_max AND spoilage_prob < orange_max
    - RED    : otherwise (at least one exceeds orange_max)
    """

    green_max: float = 0.10   # Both probs below this → GREEN
    yellow_max: float = 0.30  # Both probs below this → YELLOW (and not green)
    orange_max: float = 0.60  # Both probs below this → ORANGE (and not yellow)
    # RED = anything above orange_max on either dimension


def classify_mc_risk(
    stockout_probability: float,
    spoilage_probability: float,
    thresholds: MCRiskThresholds | None = None,
) -> RiskCategory:
    """Classify a store-SKU pair into GREEN/YELLOW/ORANGE/RED.

    Parameters
    ----------
    stockout_probability:
        Fraction of simulations [0, 1] with at least one stockout day.
    spoilage_probability:
        Fraction of simulations [0, 1] with any spoilage.
    thresholds:
        Custom thresholds; uses defaults if None.

    Returns
    -------
    RiskCategory enum value.
    """
    t = thresholds or MCRiskThresholds()

    # Composite max: either dimension being high elevates the category
    max_prob = max(stockout_probability, spoilage_probability)

    if max_prob < t.green_max:
        return RiskCategory.GREEN
    if max_prob < t.yellow_max:
        return RiskCategory.YELLOW
    if max_prob < t.orange_max:
        return RiskCategory.ORANGE
    return RiskCategory.RED


@dataclass
class RiskAssessmentRecord:
    """Full risk assessment record for one store × product pair.

    This dataclass is populated by the pipeline and persisted to SQLite and CSV.
    It contains only observed-data-derived metrics — never ground-truth.
    """

    run_id: str
    store_id: str
    store_name: str
    sku_id: str
    product_name: str
    category: str
    horizon_days: int

    # --- Monte Carlo risk metrics ---
    stockout_probability: float
    spoilage_probability: float
    expected_unmet_demand: float
    expected_waste_units: float
    expected_spoilage_cost: float
    expected_lost_revenue: float
    total_risk_exposure: float
    expected_closing_inventory: float
    excess_inventory_units: float
    inventory_to_demand_ratio: float
    avg_stockout_days: float

    # --- Expiry horizon metrics (from observed inventory lots only) ---
    expiring_1d_units: float
    expiring_3d_units: float
    expiring_7d_units: float

    # --- Classification ---
    risk_category: RiskCategory

    # --- Metadata ---
    simulation_count: int
    model_version: str
    simulated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict:
        """Serialise to a flat dict suitable for DataFrame construction or CSV export."""
        return {
            "run_id": self.run_id,
            "store_id": self.store_id,
            "store_name": self.store_name,
            "sku_id": self.sku_id,
            "product_name": self.product_name,
            "category": self.category,
            "horizon_days": self.horizon_days,
            "stockout_probability": round(self.stockout_probability, 6),
            "spoilage_probability": round(self.spoilage_probability, 6),
            "expected_unmet_demand": round(self.expected_unmet_demand, 4),
            "expected_waste_units": round(self.expected_waste_units, 4),
            "expected_spoilage_cost": round(self.expected_spoilage_cost, 4),
            "expected_lost_revenue": round(self.expected_lost_revenue, 4),
            "total_risk_exposure": round(self.total_risk_exposure, 4),
            "expected_closing_inventory": round(self.expected_closing_inventory, 4),
            "excess_inventory_units": round(self.excess_inventory_units, 4),
            "inventory_to_demand_ratio": round(self.inventory_to_demand_ratio, 6),
            "avg_stockout_days": round(self.avg_stockout_days, 4),
            "expiring_1d_units": round(self.expiring_1d_units, 4),
            "expiring_3d_units": round(self.expiring_3d_units, 4),
            "expiring_7d_units": round(self.expiring_7d_units, 4),
            "risk_category": self.risk_category.value,
            "simulation_count": self.simulation_count,
            "model_version": self.model_version,
            "simulated_at": self.simulated_at.isoformat(),
        }
