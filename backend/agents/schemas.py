"""Pydantic v2 schemas for structured Gemini reasoning and typed agent parameters.

Design Rule
-----------
Gemini provides grounded qualitative synthesis (`summary`, `rationale`, `driver_tags`,
`priority_label`, `confidence`). Any optional numerical suggestions emitted by an LLM
are NEVER trusted directly; `agents/validators.py` independently computes and enforces
all quantities, prices, transfer costs, replenishment amounts, and INR financials.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class GeminiCandidateExplanation(BaseModel):
    """Structured reasoning returned by Gemini for one pre-validated Python candidate."""

    model_config = ConfigDict(extra="ignore")

    candidate_id: str = Field(description="Exact candidate_id supplied in the input prompt.")
    summary: str = Field(min_length=5, max_length=240, description="Concise one-line operator headline.")
    rationale: str = Field(
        min_length=10,
        max_length=1200,
        description="Clear explanation citing observed inventory, forecast quantiles, and Monte Carlo risks.",
    )
    confidence: float = Field(default=0.80, description="Reasoning confidence in [0.0, 1.0].")
    priority_label: str = Field(default="MEDIUM", description="Priority label: LOW, MEDIUM, HIGH, or CRITICAL.")
    driver_tags: list[str] = Field(default_factory=list, description="Short analytical tags.")

    # Optional fields captured only so deterministic validators can audit & override untrusted LLM numbers
    proposed_qty: float | None = Field(default=None)
    proposed_discount_pct: float | None = Field(default=None)
    proposed_recovery_value: float | None = Field(default=None)


class GeminiAgentBatchResponse(BaseModel):
    """Top-level JSON schema requested from Gemini for a batch of candidates."""

    model_config = ConfigDict(extra="ignore")

    items: list[GeminiCandidateExplanation] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Typed Python-Calculated Parameter Schemas per Specialized Agent
# ---------------------------------------------------------------------------


class DemandParameters(BaseModel):
    """Deterministic demand & forecast-uncertainty metrics for DemandAgent."""

    store_name: str
    product_name: str
    category: str
    p10_7d_total: float = Field(ge=0.0)
    p50_7d_total: float = Field(ge=0.0)
    p90_7d_total: float = Field(ge=0.0)
    uncertainty_spread_ratio: float = Field(ge=0.0)
    recent_14d_observed_avg_daily: float = Field(ge=0.0)
    forecast_vs_recent_ratio: float = Field(ge=0.0)
    recent_7d_stockout_days: int = Field(ge=0)
    recommended_planning_posture: Literal[
        "CONSERVATIVE_P50", "BALANCED_BUFFER", "SURGE_GUARD_P90"
    ]
    demand_drivers: list[str] = Field(default_factory=list)


class FreshnessParameters(BaseModel):
    """Deterministic lot-level shelf-life & FEFO triage metrics for FreshnessAgent."""

    store_name: str
    product_name: str
    category: str
    batch_id: str
    expiry_date: str
    days_to_expiry: int
    shelf_life_days: int = Field(ge=1)
    quantity_on_hand: float = Field(ge=0.0)
    forecast_demand_until_expiry: float = Field(ge=0.0)
    projected_unsold_units: float = Field(ge=0.0)
    spoilage_probability: float = Field(ge=0.0, le=1.0)
    storage_requirements: str
    recommended_channel: Literal[
        "standard_fefo", "markdown_candidate", "transfer_candidate", "donation_rescue"
    ]


class TransferParameters(BaseModel):
    """Deterministic inter-store Mysuru transfer economics for TransferAgent."""

    product_name: str
    category: str
    source_store_id: str
    source_store_name: str
    source_batch_id: str
    target_store_id: str
    target_store_name: str
    transfer_qty: float = Field(gt=0.0)
    source_batch_qty_on_hand: float = Field(gt=0.0)
    receiver_expected_unmet_demand: float = Field(gt=0.0)
    batch_expiry_date: str
    days_to_expiry_now: int = Field(ge=2)
    days_to_expiry_on_arrival: int = Field(ge=1)
    storage_temp_zone: str
    unit_transfer_cost_inr: float = Field(ge=0.0)
    total_transfer_cost_inr: float = Field(ge=0.0)
    gross_recovered_value_inr: float = Field(ge=0.0)
    net_network_recovery_inr: float = Field(gt=0.0)


class MarkdownParameters(BaseModel):
    """Deterministic promotional clearance economics for MarkdownAgent."""

    store_name: str
    product_name: str
    category: str
    batch_id: str
    expiry_date: str
    days_to_expiry: int = Field(ge=1)
    batch_qty_on_hand: float = Field(gt=0.0)
    allocated_transfer_qty: float = Field(ge=0.0)
    eligible_units: float = Field(gt=0.0)
    projected_unsold_without_markdown: float = Field(gt=0.0)
    current_price: float = Field(gt=0.0)
    unit_cost: float = Field(gt=0.0)
    price_floor_inr: float = Field(gt=0.0)
    recommended_discount_pct: float = Field(ge=0.05, le=0.50)
    discounted_price: float = Field(gt=0.0)
    promo_elasticity: float = Field(ge=0.0)
    estimated_incremental_units_sold: float = Field(gt=0.0)
    projected_revenue_recovered_inr: float = Field(gt=0.0)
    net_benefit_vs_spoilage_inr: float = Field(gt=0.0)


class ReplenishmentParameters(BaseModel):
    """Deterministic next-cycle replenishment parameters for ReplenishmentAgent."""

    store_name: str
    product_name: str
    category: str
    current_active_stock: float = Field(ge=0.0)
    inbound_transfer_units: float = Field(ge=0.0)
    expiring_within_cycle_units: float = Field(ge=0.0)
    baseline_policy_order_qty: float = Field(ge=0.0)
    recommended_order_qty: float = Field(ge=0.0)
    shelf_life_order_ceiling: float = Field(ge=0.0)
    order_delta_vs_policy: float
    arrival_date: str
    expected_lot_expiry_date: str
    shelf_life_days: int = Field(ge=1)
    reorder_cycle_days: int = Field(ge=1)
    store_reorder_bias: float = Field(gt=0.0)
    no_repl_stockout_prob: float = Field(ge=0.0, le=1.0)
    policy_stockout_prob: float = Field(ge=0.0, le=1.0)
    policy_spoilage_prob: float = Field(ge=0.0, le=1.0)
