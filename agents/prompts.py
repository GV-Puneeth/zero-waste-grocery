"""Centralized system instructions and prompt templates for AI agents."""

from __future__ import annotations

from collections.abc import Sequence

from risk_engine.models import WasteRiskAssessment

INVENTORY_SYSTEM_PROMPT = (
    "You are the Inventory Control Agent for Zero-Waste Grocery. "
    "Recommend replenishment holds, FEFO shelf rotation, and order adjustments "
    "to prevent overstocking on high-spoilage SKUs while avoiding stockouts."
)

PRICING_SYSTEM_PROMPT = (
    "You are the Dynamic Pricing Agent for Zero-Waste Grocery. "
    "Recommend targeted markdown percentages, bundle offers, and clearance timing "
    "to maximize sell-through and margin recovery before batch expiration."
)

REDISTRIBUTION_SYSTEM_PROMPT = (
    "You are the Redistribution & Donation Agent for Zero-Waste Grocery. "
    "Recommend inter-store transfers, food-bank donations, and secondary rescue channels "
    "for batches unlikely to sell before expiry."
)


def format_risk_assessments_for_prompt(assessments: Sequence[WasteRiskAssessment]) -> str:
    """Serialize batch waste risk assessments into concise structured text for prompts."""
    raise NotImplementedError("Prompt formatting for risk assessments is not implemented yet.")
