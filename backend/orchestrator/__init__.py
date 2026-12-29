"""Multi-agent pipeline orchestration package."""

from typing import TYPE_CHECKING, Any

from orchestrator.state import PipelineRunResult, WorkflowState, WorkflowStep

if TYPE_CHECKING:
    from orchestrator.workflow import ZeroWasteOrchestrator, build_default_five_agents

__all__ = [
    "PipelineRunResult",
    "WorkflowState",
    "WorkflowStep",
    "ZeroWasteOrchestrator",
    "build_default_five_agents",
]


def __getattr__(name: str) -> Any:
    if name in {"ZeroWasteOrchestrator", "build_default_five_agents"}:
        from orchestrator import workflow as _wf

        return getattr(_wf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
