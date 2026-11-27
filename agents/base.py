"""Shared base classes and contracts for Zero-Waste Grocery decision agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from agents.gemini_client import GeminiClient
from risk_engine.models import WasteRiskAssessment


class AgentRole(str, Enum):
    """Specialized agent responsibilities in the waste-mitigation workflow."""

    INVENTORY = "inventory"
    PRICING = "pricing"
    REDISTRIBUTION = "redistribution"


@dataclass(frozen=True)
class AgentContext:
    """Normalized state snapshot passed to agents for decision making."""

    store_id: str
    as_of_date: date
    risk_assessments: Sequence[WasteRiskAssessment]
    constraints: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentRecommendation:
    """Structured waste-mitigation action proposed by an AI agent."""

    agent_role: AgentRole
    store_id: str
    sku_id: str
    batch_id: str
    action_type: str
    summary: str
    rationale: str
    parameters: dict[str, Any] = field(default_factory=dict)
    expected_waste_reduction_units: float = 0.0
    expected_recovery_value: float = 0.0
    confidence: float = 0.0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class BaseAgent(ABC):
    """Abstract base class shared by all Gemini-powered grocery agents."""

    def __init__(self, gemini_client: GeminiClient) -> None:
        self.gemini_client = gemini_client

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        """Role identifier for this agent."""

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """Role-specific system instruction guiding Gemini reasoning."""

    @abstractmethod
    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        """Analyze current waste risks and return structured recommendations."""
