"""Spoilage and waste risk assessment engine — Phase 4: Monte Carlo risk engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from risk_engine.models import RiskLevel, SpoilageAlert, WasteRiskAssessment
from risk_engine.monte_carlo import (
    SCENARIO_NO_REPLENISHMENT,
    SCENARIO_POLICY_REPLENISHMENT,
    MonteCarloConfig,
    MonteCarloSimulator,
    PairScenarioComparison,
    SimulationResult,
    deterministic_pair_seed,
)
from risk_engine.replenishment_policy import (
    PolicyReplenishmentPlan,
    ReplenishmentPolicyConfig,
    build_no_replenishment_plan,
    build_policy_replenishment_plan,
    compute_policy_coverage_days,
)
from risk_engine.risk_classifier import (
    MCRiskThresholds,
    RiskAssessmentRecord,
    RiskCategory,
    classify_mc_risk,
)
from risk_engine.spoilage_scorer import SpoilageScorer
from risk_engine.thresholds import RiskThresholds, classify_risk_level

if TYPE_CHECKING:
    from risk_engine.pipeline import (
        ScenarioComparisonBundle,
        run_monte_carlo_risk_pipeline,
        run_monte_carlo_scenario_comparison,
    )

_LAZY_PIPELINE_EXPORTS = {
    "ScenarioComparisonBundle",
    "run_monte_carlo_risk_pipeline",
    "run_monte_carlo_scenario_comparison",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve pipeline entrypoints so `python -m risk_engine.pipeline` runs cleanly."""
    if name in _LAZY_PIPELINE_EXPORTS:
        from risk_engine import pipeline as _pipeline

        return getattr(_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Legacy models
    "RiskLevel",
    "RiskThresholds",
    "SpoilageAlert",
    "SpoilageScorer",
    "WasteRiskAssessment",
    "classify_risk_level",
    # Phase 4 Monte Carlo & Scenario Comparison
    "MCRiskThresholds",
    "MonteCarloConfig",
    "MonteCarloSimulator",
    "PairScenarioComparison",
    "PolicyReplenishmentPlan",
    "ReplenishmentPolicyConfig",
    "RiskAssessmentRecord",
    "RiskCategory",
    "SCENARIO_NO_REPLENISHMENT",
    "SCENARIO_POLICY_REPLENISHMENT",
    "ScenarioComparisonBundle",
    "SimulationResult",
    "build_no_replenishment_plan",
    "build_policy_replenishment_plan",
    "classify_mc_risk",
    "compute_policy_coverage_days",
    "deterministic_pair_seed",
    "run_monte_carlo_risk_pipeline",
    "run_monte_carlo_scenario_comparison",
]
