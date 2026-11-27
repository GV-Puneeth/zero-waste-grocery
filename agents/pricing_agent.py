"""Dynamic markdown and promotional pricing agent."""

from __future__ import annotations

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.prompts import PRICING_SYSTEM_PROMPT


class PricingAgent(BaseAgent):
    """Proposes time-decay markdowns and bundles to accelerate clearance."""

    @property
    def role(self) -> AgentRole:
        """Return Pricing agent role."""
        return AgentRole.PRICING

    @property
    def system_prompt(self) -> str:
        """Return system instruction for dynamic pricing."""
        return PRICING_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        """Generate dynamic discount actions for near-expiry inventory."""
        raise NotImplementedError("PricingAgent reasoning logic is not implemented yet.")
