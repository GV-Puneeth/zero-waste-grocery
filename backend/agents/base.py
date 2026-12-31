"""Shared base classes and contracts for Zero-Waste Grocery decision agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any

from agents.gemini_client import GeminiClient
from risk_engine.models import WasteRiskAssessment

if TYPE_CHECKING:
    from agents.context_builder import NetworkAgentContext


class AgentRole(str, Enum):
    """Specialized agent responsibilities in the Zero-Waste Grocery workflow."""

    # Phase 5 five specialized agents
    DEMAND = "demand"
    FRESHNESS = "freshness"
    REPLENISHMENT = "replenishment"
    MARKDOWN = "markdown"
    TRANSFER = "transfer"

    # Legacy scaffold aliases preserved for backward compatibility
    INVENTORY = "inventory"
    PRICING = "pricing"
    REDISTRIBUTION = "redistribution"


class ApprovalStatus(str, Enum):
    """Human-in-the-loop review states. Approval never auto-mutates inventory."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class AgentContext:
    """Normalized state snapshot passed to agents for decision making."""

    store_id: str | None
    as_of_date: date
    risk_assessments: Sequence[WasteRiskAssessment] = field(default_factory=tuple)
    constraints: dict[str, Any] = field(default_factory=dict)
    network_context: NetworkAgentContext | None = None


@dataclass(frozen=True)
class AgentRecommendation:
    """Structured, human-supervised recommendation proposed by an AI agent.

    All numerical fields (`expected_waste_reduction_units`, `expected_recovery_value`,
    and numeric `parameters`) are computed and validated deterministically in Python.
    """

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
    recommendation_id: str = ""
    run_id: str = ""
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    generation_source: str = "deterministic_fallback"
    validation_flags: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize recommendation into a flat dictionary for SQLite/DataFrame use."""
        return {
            "recommendation_id": self.recommendation_id,
            "run_id": self.run_id,
            "agent_role": self.agent_role.value,
            "store_id": self.store_id,
            "sku_id": self.sku_id,
            "batch_id": self.batch_id,
            "action_type": self.action_type,
            "summary": self.summary,
            "rationale": self.rationale,
            "parameters": dict(self.parameters),
            "expected_waste_reduction_units": round(float(self.expected_waste_reduction_units), 4),
            "expected_recovery_value": round(float(self.expected_recovery_value), 2),
            "confidence": round(float(self.confidence), 4),
            "approval_status": self.approval_status.value,
            "generation_source": self.generation_source,
            "validation_flags": list(self.validation_flags),
            "created_at": self.created_at.isoformat(),
        }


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

    def _require_network_context(self, context: AgentContext) -> NetworkAgentContext:
        """Extract validated NetworkAgentContext from AgentContext."""
        if context.network_context is None:
            raise ValueError(
                f"{type(self).__name__} requires `context.network_context` built via `build_network_agent_context`."
            )
        return context.network_context

    def _request_gemini_explanations(
        self,
        agent_title: str,
        as_of_date: date,
        prompt_candidates: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        """Request structured explanations from Gemini, degrading safely to `{}` on any failure."""
        if not prompt_candidates or not self.gemini_client.is_available:
            return {}

        from agents.gemini_client import GeminiClientError, sanitize_error_message
        from agents.prompts import build_candidates_prompt
        from agents.schemas import GeminiAgentBatchResponse

        prompt = build_candidates_prompt(
            agent_title=agent_title,
            as_of_date=as_of_date,
            candidates=prompt_candidates,
        )
        try:
            parsed = self.gemini_client.generate_parsed(
                prompt=prompt,
                response_schema=GeminiAgentBatchResponse,
                system_instruction=self.system_prompt,
            )
            valid_ids = {str(c.get("candidate_id", "")) for c in prompt_candidates}
            return {
                item.candidate_id: item
                for item in parsed.items
                if item.candidate_id in valid_ids
            }
        except GeminiClientError:
            return {}
        except Exception as exc:
            _ = sanitize_error_message(str(exc), self.gemini_client.config.api_key)
            return {}

    @abstractmethod
    def run(self, context: AgentContext) -> list[AgentRecommendation]:
        """Analyze observed telemetry/forecasts/risks and return PENDING recommendations."""
