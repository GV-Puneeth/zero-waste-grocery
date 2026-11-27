"""Evaluation runner combining model accuracy and business ROI reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from evaluation.business_metrics import BusinessImpactReport
from evaluation.forecast_metrics import ForecastMetricReport


@dataclass(frozen=True)
class EvaluationReport:
    """Unified evaluation output spanning statistical and business dimensions."""

    run_id: str
    forecast_metrics: ForecastMetricReport | None = None
    business_metrics: BusinessImpactReport | None = None
    evaluated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class EvaluationRunner:
    """Coordinates backtesting and operational impact evaluation runs."""

    def evaluate_forecasts(self, actuals_df: pd.DataFrame, predictions_df: pd.DataFrame) -> ForecastMetricReport:
        """Evaluate demand predictions against ground-truth sales observations."""
        raise NotImplementedError("Forecast evaluation runner is not implemented yet.")

    def evaluate_run(
        self,
        run_id: str,
        actuals_df: pd.DataFrame | None = None,
        predictions_df: pd.DataFrame | None = None,
        assessments_df: pd.DataFrame | None = None,
        actions_df: pd.DataFrame | None = None,
    ) -> EvaluationReport:
        """Produce a combined EvaluationReport for a pipeline execution."""
        raise NotImplementedError("Combined evaluation runner is not implemented yet.")
