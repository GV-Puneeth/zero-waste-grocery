"""Chronological training and evaluation pipeline for LightGBM quantile models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config.settings import PROJECT_ROOT, get_settings
from data.loader import CSVDataLoader
from database.connection import DatabaseConnection
from database.db import has_simulated_data, load_observed_forecast_inputs, save_forecast_run
from forecasting.evaluation import QuantileEvaluationReport, evaluate_quantile_predictions
from forecasting.features import FEATURE_COLUMNS, build_forecast_features
from forecasting.model import QuantileLightGBMForecaster, QuantileModelConfig
from forecasting.preprocessing import ObservedDataPreprocessor, PreprocessingReport


@dataclass(frozen=True)
class ChronologicalSplits:
    """Strictly time-ordered train, validation, and test DataFrames."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str


@dataclass(frozen=True)
class TrainingOutput:
    """Artifacts and metrics returned after training and evaluating quantile models."""

    run_id: str
    model_version: str
    forecaster: QuantileLightGBMForecaster
    splits: ChronologicalSplits
    preprocessing_report: PreprocessingReport
    evaluation_report: QuantileEvaluationReport
    artifact_dir: Path
    report_path: Path


def chronological_split(
    feature_df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> ChronologicalSplits:
    """Split feature rows strictly by ordered unique dates into train/val/test."""
    if not (0.4 <= train_frac <= 0.85) or not (0.05 <= val_frac <= 0.30) or (train_frac + val_frac >= 0.95):
        raise ValueError("Invalid chronological split fractions.")

    unique_dates = sorted(pd.to_datetime(feature_df["date"]).dt.normalize().unique())
    n_dates = len(unique_dates)
    if n_dates < 30:
        raise ValueError(f"Need at least 30 distinct feature dates for train/val/test split, got {n_dates}")

    train_cutoff_idx = max(1, int(n_dates * train_frac))
    val_cutoff_idx = max(train_cutoff_idx + 1, int(n_dates * (train_frac + val_frac)))
    if val_cutoff_idx >= n_dates:
        val_cutoff_idx = n_dates - 1

    train_dates = set(unique_dates[:train_cutoff_idx])
    val_dates = set(unique_dates[train_cutoff_idx:val_cutoff_idx])
    test_dates = set(unique_dates[val_cutoff_idx:])

    norm_dates = pd.to_datetime(feature_df["date"]).dt.normalize()
    train_df = feature_df[norm_dates.isin(train_dates)].reset_index(drop=True)
    val_df = feature_df[norm_dates.isin(val_dates)].reset_index(drop=True)
    test_df = feature_df[norm_dates.isin(test_dates)].reset_index(drop=True)

    return ChronologicalSplits(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        train_start=pd.Timestamp(min(train_dates)).strftime("%Y-%m-%d"),
        train_end=pd.Timestamp(max(train_dates)).strftime("%Y-%m-%d"),
        val_start=pd.Timestamp(min(val_dates)).strftime("%Y-%m-%d"),
        val_end=pd.Timestamp(max(val_dates)).strftime("%Y-%m-%d"),
        test_start=pd.Timestamp(min(test_dates)).strftime("%Y-%m-%d"),
        test_end=pd.Timestamp(max(test_dates)).strftime("%Y-%m-%d"),
    )


def load_observed_inputs(
    db_path: Path | None = None,
    csv_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load strictly observed historical datasets from SQLite or observed CSVs."""
    settings = get_settings()
    target_db = Path(db_path) if db_path is not None else settings.database.sqlite_path
    db = DatabaseConnection(target_db)
    if has_simulated_data(db):
        return load_observed_forecast_inputs(db)

    source_dir = Path(csv_dir) if csv_dir is not None else (PROJECT_ROOT / "backend" / "data" / "generated")
    loader = CSVDataLoader(source_dir)
    return {
        "stores": loader.load_stores(),
        "products": loader.load_products(),
        "sales": loader.load_sales(),
        "inventory": loader.load_daily_inventory(),
        "weather": loader.load_weather(),
        "holidays": loader.load_holidays(),
        "promotions": loader.load_promotions(),
    }


def train_quantile_forecaster(
    db_path: Path | None = None,
    csv_dir: Path | None = None,
    artifact_dir: Path | None = None,
    forecast_output_dir: Path | None = None,
    model_config: QuantileModelConfig | None = None,
    persist_db: bool = True,
) -> TrainingOutput:
    """Execute observed-only preprocessing, feature engineering, LightGBM training, and evaluation."""
    settings = get_settings()
    target_db = Path(db_path) if db_path is not None else settings.database.sqlite_path
    target_artifact_dir = Path(artifact_dir) if artifact_dir is not None else (settings.paths.model_dir / "lightgbm_quantile")
    target_forecast_dir = Path(forecast_output_dir) if forecast_output_dir is not None else (settings.paths.storage_dir / "forecasts")
    target_forecast_dir.mkdir(parents=True, exist_ok=True)

    inputs = load_observed_inputs(db_path=target_db, csv_dir=csv_dir)

    preprocessor = ObservedDataPreprocessor()
    prep_result = preprocessor.preprocess(
        sales_df=inputs["sales"],
        inventory_df=inputs["inventory"],
        stores_df=inputs["stores"],
        products_df=inputs["products"],
        weather_df=inputs["weather"],
        holidays_df=inputs["holidays"],
        promotions_df=inputs["promotions"],
    )

    feature_df = build_forecast_features(prep_result.data, drop_warmup_rows=True)
    splits = chronological_split(feature_df)

    cfg = model_config or QuantileModelConfig.from_forecast_config(settings.forecast)
    forecaster = QuantileLightGBMForecaster(cfg)
    forecaster.fit(
        train_df=splits.train_df,
        val_df=splits.val_df,
        target_col="target_demand",
        weight_col="sample_weight",
        feature_columns=list(FEATURE_COLUMNS),
    )

    test_preds = forecaster.predict_quantiles(splits.test_df)
    eval_report = evaluate_quantile_predictions(splits.test_df, test_preds)

    forecaster.save(target_artifact_dir)

    trained_at = forecaster.trained_at or datetime.now(timezone.utc).isoformat()
    run_id = f"lgbm_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"

    report_payload = {
        "run_id": run_id,
        "model_version": cfg.model_version,
        "trained_at": trained_at,
        "splits": {
            "train_start": splits.train_start,
            "train_end": splits.train_end,
            "train_rows": len(splits.train_df),
            "val_start": splits.val_start,
            "val_end": splits.val_end,
            "val_rows": len(splits.val_df),
            "test_start": splits.test_start,
            "test_end": splits.test_end,
            "test_rows": len(splits.test_df),
        },
        "preprocessing": asdict(prep_result.report),
        "evaluation": asdict(eval_report),
        "best_iterations": {str(k): v for k, v in forecaster.best_iterations.items()},
        "artifact_dir": str(target_artifact_dir),
    }
    report_path = target_forecast_dir / "training_report.json"
    report_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    if persist_db:
        save_forecast_run(
            DatabaseConnection(target_db),
            {
                "run_id": run_id,
                "model_version": cfg.model_version,
                "trained_at": trained_at,
                "train_start": splits.train_start,
                "train_end": splits.train_end,
                "val_start": splits.val_start,
                "val_end": splits.val_end,
                "test_start": splits.test_start,
                "test_end": splits.test_end,
                "mae": eval_report.mae,
                "rmse": eval_report.rmse,
                "wmape": eval_report.wmape,
                "pinball_p10": eval_report.pinball_p10,
                "pinball_p50": eval_report.pinball_p50,
                "pinball_p90": eval_report.pinball_p90,
                "mean_pinball_loss": eval_report.mean_pinball_loss,
                "coverage_80pct": eval_report.coverage_80pct,
                "baseline_mae": eval_report.baseline_mae,
                "baseline_rmse": eval_report.baseline_rmse,
                "baseline_wmape": eval_report.baseline_wmape,
                "eligible_test_rows": eval_report.eligible_test_rows,
                "censored_test_rows": eval_report.censored_test_rows,
                "artifact_path": str(target_artifact_dir),
            },
        )

    return TrainingOutput(
        run_id=run_id,
        model_version=cfg.model_version,
        forecaster=forecaster,
        splits=splits,
        preprocessing_report=prep_result.report,
        evaluation_report=eval_report,
        artifact_dir=target_artifact_dir,
        report_path=report_path,
    )


def main() -> None:
    """Train LightGBM quantile models on observed data and print evaluation metrics."""
    out = train_quantile_forecaster()
    ev = out.evaluation_report
    print(f"Trained {out.model_version} (run_id={out.run_id})")
    print(f"Splits: train [{out.splits.train_start}..{out.splits.train_end}], val [{out.splits.val_start}..{out.splits.val_end}], test [{out.splits.test_start}..{out.splits.test_end}]")
    print(f"Model (eligible n={ev.eligible_test_rows:,}, censored excluded={ev.censored_test_rows:,}): MAE={ev.mae:.3f}, RMSE={ev.rmse:.3f}, WAPE={ev.wmape:.4f}")
    print(f"Quantile Pinball: P10={ev.pinball_p10:.3f}, P50={ev.pinball_p50:.3f}, P90={ev.pinball_p90:.3f}, Mean={ev.mean_pinball_loss:.3f}, 80% Coverage={ev.coverage_80pct:.3f}")
    print(f"Weekday Baseline: MAE={ev.baseline_mae:.3f}, RMSE={ev.baseline_rmse:.3f}, WAPE={ev.baseline_wmape:.4f}")


if __name__ == "__main__":
    main()
