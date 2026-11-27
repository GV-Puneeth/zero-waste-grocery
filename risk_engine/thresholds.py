"""Configurable risk thresholds and classification helpers."""

from __future__ import annotations

from dataclasses import dataclass

from config.settings import RiskConfig
from risk_engine.models import RiskLevel


@dataclass(frozen=True)
class RiskThresholds:
    """Boundary values mapping continuous risk scores [0, 1] to RiskLevel."""

    medium: float = 0.40
    high: float = 0.70
    critical: float = 0.85
    expiry_lookahead_days: int = 7

    @classmethod
    def from_config(cls, config: RiskConfig) -> RiskThresholds:
        """Create RiskThresholds from application RiskConfig."""
        return cls(
            medium=config.medium_threshold,
            high=config.high_threshold,
            critical=config.critical_threshold,
            expiry_lookahead_days=config.expiry_lookahead_days,
        )


def classify_risk_level(risk_score: float, thresholds: RiskThresholds) -> RiskLevel:
    """Classify a normalized risk score [0.0, 1.0] into a discrete RiskLevel."""
    if risk_score >= thresholds.critical:
        return RiskLevel.CRITICAL
    if risk_score >= thresholds.high:
        return RiskLevel.HIGH
    if risk_score >= thresholds.medium:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW
