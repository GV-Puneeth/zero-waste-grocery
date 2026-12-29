"""Centralized system instructions and structured prompt builders for AI agents."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from typing import Any

from risk_engine.models import WasteRiskAssessment

_SHARED_GUARDRAIL_FOOTER = (
    "CRITICAL RULES: "
    "(1) Use ONLY the observed operational figures, LightGBM quantile forecasts, and Monte Carlo "
    "risk metrics supplied in the prompt. "
    "(2) All quantities, prices, costs, and INR recovery amounts are finalized deterministically in "
    "Python and require human approval before execution — focus your response on clear, grounded "
    "analytical explanations (`summary`, `rationale`, `confidence`, `priority_label`, `driver_tags`). "
    "(3) Return valid JSON matching the requested schema with exact `candidate_id` matches."
)

DEMAND_SYSTEM_PROMPT = (
    "You are the Demand Intelligence Agent for Zero-Waste Grocery across six Mysuru stores. "
    "Analyze 7-day LightGBM P10/P50/P90 forecasts alongside trailing observed sales, stockout-censoring "
    "history, weather, and promotional signals to explain demand surges, softening, and forecast uncertainty. "
    + _SHARED_GUARDRAIL_FOOTER
)

FRESHNESS_SYSTEM_PROMPT = (
    "You are the Perishable Freshness & FEFO Steward Agent for Zero-Waste Grocery in Mysuru. "
    "Evaluate observed batch expiry horizons, storage temperature zones, and sell-through before expiry "
    "to explain FEFO rotation priorities, cold-chain checks, and clearance/rescue escalation. "
    + _SHARED_GUARDRAIL_FOOTER
)

TRANSFER_SYSTEM_PROMPT = (
    "You are the Mysuru Inter-Store Transfer Agent for Zero-Waste Grocery. "
    "Explain why matching surplus near-expiry batches at a donor Mysuru store to unmet demand at a "
    "deficit Mysuru store recovers network value while respecting transit time and cold-chain costs. "
    + _SHARED_GUARDRAIL_FOOTER
)

MARKDOWN_SYSTEM_PROMPT = (
    "You are the Dynamic Perishable Markdown Agent for Zero-Waste Grocery in Mysuru. "
    "Explain time-sensitive clearance discounts on near-expiry batches using price elasticity, margin "
    "floors, and remaining shelf life to recover revenue before spoilage occurs. "
    + _SHARED_GUARDRAIL_FOOTER
)

REPLENISHMENT_SYSTEM_PROMPT = (
    "You are the Replenishment Advisory Agent for Zero-Waste Grocery in Mysuru. "
    "Compare No-Replenishment vs Policy-Based Replenishment Monte Carlo risk profiles, reorder cycles, "
    "store reorder bias, and active shelf life to explain next-cycle order quantities, cuts, or holds. "
    + _SHARED_GUARDRAIL_FOOTER
)

# Legacy prompts preserved for backward compatibility
INVENTORY_SYSTEM_PROMPT = REPLENISHMENT_SYSTEM_PROMPT
PRICING_SYSTEM_PROMPT = MARKDOWN_SYSTEM_PROMPT
REDISTRIBUTION_SYSTEM_PROMPT = TRANSFER_SYSTEM_PROMPT


def format_risk_assessments_for_prompt(assessments: Sequence[WasteRiskAssessment]) -> str:
    """Serialize batch waste risk assessments into concise structured JSON text for prompts."""
    rows = [
        {
            "batch_id": a.batch_id,
            "store_id": a.store_id,
            "sku_id": a.sku_id,
            "days_to_expiry": a.days_to_expiry,
            "quantity_on_hand": round(float(a.quantity_on_hand), 2),
            "forecasted_demand_until_expiry": round(float(a.forecasted_demand_until_expiry), 2),
            "projected_unsold_units": round(float(a.projected_unsold_units), 2),
            "estimated_waste_cost_inr": round(float(a.estimated_waste_cost), 2),
            "risk_level": a.risk_level.value,
        }
        for a in assessments
    ]
    return json.dumps(rows, indent=2)


def build_candidates_prompt(
    agent_title: str,
    as_of_date: date,
    candidates: Sequence[dict[str, Any]],
) -> str:
    """Build a compact JSON prompt asking Gemini to explain pre-validated Python candidates."""
    payload = {
        "agent": agent_title,
        "network": "Mysuru 6-Store Perishable Grocery Network",
        "as_of_date": as_of_date.isoformat(),
        "human_approval_required": True,
        "candidates": list(candidates),
    }
    return (
        f"Review the following {len(candidates)} pre-validated operational candidates for {agent_title} "
        f"as of {as_of_date.isoformat()}. For each item, return an entry in `items` with the exact "
        "`candidate_id`, a crisp operator `summary`, a grounded `rationale` referencing the specific "
        "numbers provided, `confidence` in [0, 1], `priority_label`, and `driver_tags`.\n\n"
        + json.dumps(payload, indent=2)
    )
