"""Redistribution, inter-store transfer, and donation decision agent."""

from __future__ import annotations

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.prompts import REDISTRIBUTION_SYSTEM_PROMPT


class RedistributionAgent(BaseAgent):
    """Routes surplus perishable inventory to transfers, rescue partners, or food banks."""

    @property
    def role(self) -> AgentRole:
        """Return Redistribution agent role."""
        return AgentRole.REDISTRIBUTION

    @property
    def system_prompt(self) -> str:
        """Return system instruction for redistribution and donation routing."""
        return REDISTRIBUTION_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        """Generate transfer or donation recommendations for surplus batches."""
        raise NotImplementedError("RedistributionAgent reasoning logic is not implemented yet.")
