"""Statistical accuracy metrics for demand forecasting evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForecastMetricReport:
    """Aggregated error metrics summarizing demand forecast quality."""

    mae: float
    rmse: float
    mape: float
    wmape: float
    bias: float


def _as_float_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce actual and predicted vectors to 1D float64 arrays."""
    actual = np.asarray(y_true, dtype=np.float64).ravel()
    pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if actual.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true {actual.shape} vs y_pred {pred.shape}")
    if actual.size == 0:
        raise ValueError("Cannot compute forecast metrics on empty arrays.")
    return actual, pred


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Mean Absolute Error between actual and predicted demand."""
    actual, pred = _as_float_arrays(y_true, y_pred)
    return float(np.mean(np.abs(actual - pred)))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Root Mean Squared Error between actual and predicted demand."""
    actual, pred = _as_float_arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((actual - pred) ** 2)))


def compute_wmape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute Weighted Mean Absolute Percentage Error across SKU volumes."""
    actual, pred = _as_float_arrays(y_true, y_pred)
    denom = float(np.sum(np.abs(actual)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(np.abs(actual - pred)) / denom)


def compute_pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Compute mean pinball (quantile) loss for a target quantile in (0, 1)."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"Quantile must be in (0, 1), got {quantile}")
    actual, pred = _as_float_arrays(y_true, y_pred)
    diff = actual - pred
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> ForecastMetricReport:
    """Compute full statistical accuracy report for point forecast arrays."""
    actual, pred = _as_float_arrays(y_true, y_pred)
    nonzero = actual > 0.0
    mape = float(np.mean(np.abs(actual[nonzero] - pred[nonzero]) / actual[nonzero])) if np.any(nonzero) else 0.0
    bias = float(np.mean(pred - actual))
    return ForecastMetricReport(
        mae=compute_mae(actual, pred),
        rmse=compute_rmse(actual, pred),
        mape=mape,
        wmape=compute_wmape(actual, pred),
        bias=bias,
    )
