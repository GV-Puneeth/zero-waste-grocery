"""Observed-only forecast evaluation and weekday baseline benchmarking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from evaluation.forecast_metrics import (
    compute_mae,
    compute_pinball_loss,
    compute_rmse,
    compute_wmape,
)
from forecasting.preprocessing import assert_no_ground_truth_columns


@dataclass(frozen=True)
class QuantileEvaluationReport:
    """Evaluation summary strictly computed on observed test records."""

    eligible_test_rows: int
    censored_test_rows: int
    total_test_rows: int
    mae: float
    rmse: float
    wmape: float
    pinball_p10: float
    pinball_p50: float
    pinball_p90: float
    mean_pinball_loss: float
    coverage_80pct: float
    baseline_mae: float
    baseline_rmse: float
    baseline_wmape: float
    all_observed_mae: float
    all_observed_wmape: float
    limitations_note: str


def evaluate_quantile_predictions(
    test_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    target_col: str = "observed_units_sold",
    baseline_col: str = "same_weekday_avg_4w",
) -> QuantileEvaluationReport:
    """Evaluate P10/P50/P90 forecasts on eligible uncensored observed records vs. baseline.

    Stockout-censored records (`is_stockout_censored == 1`) reflect constrained inventory
    rather than unconstrained demand. Primary metrics are therefore reported on
    uncensored eligible test rows, with full-test metrics included for transparency.
    """
    assert_no_ground_truth_columns(test_df, "evaluation_test_df")

    eval_frame = test_df.reset_index(drop=True).copy()
    preds_aligned = preds_df.reset_index(drop=True)

    eligible_mask = eval_frame["is_stockout_censored"] == 0
    if not eligible_mask.any():
        raise ValueError("No eligible uncensored test records available for observed evaluation.")

    y_elig = eval_frame.loc[eligible_mask, target_col].to_numpy(dtype=np.float64)
    p10_elig = preds_aligned.loc[eligible_mask, "p10_demand"].to_numpy(dtype=np.float64)
    p50_elig = preds_aligned.loc[eligible_mask, "p50_demand"].to_numpy(dtype=np.float64)
    p90_elig = preds_aligned.loc[eligible_mask, "p90_demand"].to_numpy(dtype=np.float64)
    base_elig = (
        eval_frame.loc[eligible_mask, baseline_col]
        .fillna(0.0)
        .clip(lower=0.0)
        .to_numpy(dtype=np.float64)
    )

    p10_loss = compute_pinball_loss(y_elig, p10_elig, 0.10)
    p50_loss = compute_pinball_loss(y_elig, p50_elig, 0.50)
    p90_loss = compute_pinball_loss(y_elig, p90_elig, 0.90)
    coverage_80 = float(np.mean((y_elig >= p10_elig) & (y_elig <= p90_elig)))

    y_all = eval_frame[target_col].to_numpy(dtype=np.float64)
    p50_all = preds_aligned["p50_demand"].to_numpy(dtype=np.float64)

    censored_rows = int((~eligible_mask).sum())
    limitations = (
        f"Evaluated on {int(eligible_mask.sum()):,} uncensored observed records "
        f"({censored_rows:,} stockout-censored test records excluded from primary metrics because "
        "observed sales understate true demand during stockouts; minor POS noise and survivor bias "
        "remain until Phase 5 ground-truth backtesting)."
    )

    return QuantileEvaluationReport(
        eligible_test_rows=int(eligible_mask.sum()),
        censored_test_rows=censored_rows,
        total_test_rows=len(eval_frame),
        mae=compute_mae(y_elig, p50_elig),
        rmse=compute_rmse(y_elig, p50_elig),
        wmape=compute_wmape(y_elig, p50_elig),
        pinball_p10=p10_loss,
        pinball_p50=p50_loss,
        pinball_p90=p90_loss,
        mean_pinball_loss=float((p10_loss + p50_loss + p90_loss) / 3.0),
        coverage_80pct=coverage_80,
        baseline_mae=compute_mae(y_elig, base_elig),
        baseline_rmse=compute_rmse(y_elig, base_elig),
        baseline_wmape=compute_wmape(y_elig, base_elig),
        all_observed_mae=compute_mae(y_all, p50_all),
        all_observed_wmape=compute_wmape(y_all, p50_all),
        limitations_note=limitations,
    )
