"""Inventory replenishment and shelf-rotation decision agent."""

from __future__ import annotations

from agents.base import AgentContext, AgentRecommendation, AgentRole, BaseAgent
from agents.prompts import INVENTORY_SYSTEM_PROMPT


class InventoryAgent(BaseAgent):
    """Proposes replenishment holds, order cuts, and FEFO stock prioritization."""

    @property
    def role(self) -> AgentRole:
        """Return Inventory agent role."""
        return AgentRole.INVENTORY

    @property
    def system_prompt(self) -> str:
        """Return system instruction for inventory optimization."""
        return INVENTORY_SYSTEM_PROMPT

    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        """Generate inventory control actions for at-risk perishable batches."""
        raise NotImplementedError("InventoryAgent reasoning logic is not implemented yet.")
