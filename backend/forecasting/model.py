"""LightGBM probabilistic quantile regression models (P10, P50, P90)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from config.settings import ForecastConfig
from forecasting.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS


@dataclass(frozen=True)
class QuantileModelConfig:
    """Hyperparameters for LightGBM quantile regressors."""

    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90)
    learning_rate: float = 0.05
    num_leaves: int = 31
    n_estimators: int = 400
    min_child_samples: int = 25
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    random_seed: int = 42
    early_stopping_rounds: int = 35
    model_version: str = "lgbm-quantile-v1"

    @classmethod
    def from_forecast_config(cls, config: ForecastConfig, model_version: str = "lgbm-quantile-v1") -> QuantileModelConfig:
        """Create QuantileModelConfig from application ForecastConfig."""
        return cls(
            learning_rate=config.learning_rate,
            num_leaves=config.num_leaves,
            n_estimators=max(config.n_estimators, 300),
            random_seed=config.random_seed,
            model_version=model_version,
        )


class QuantileLightGBMForecaster:
    """Trains and serves P10, P50, and P90 LightGBM quantile demand models."""

    def __init__(self, config: QuantileModelConfig | None = None) -> None:
        self.config = config or QuantileModelConfig()
        self.models: dict[float, lgb.Booster] = {}
        self.feature_columns: list[str] = list(FEATURE_COLUMNS)
        self.categorical_categories: dict[str, list[str]] = {}
        self.best_iterations: dict[float, int] = {}
        self.trained_at: str | None = None

    def _fit_categorical_schema(self, df: pd.DataFrame) -> None:
        self.categorical_categories = {
            col: sorted(df[col].astype(str).unique().tolist())
            for col in CATEGORICAL_FEATURES
            if col in self.feature_columns
        }

    def _prepare_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.feature_columns].copy()
        for col, categories in self.categorical_categories.items():
            X[col] = pd.Categorical(X[col].astype(str), categories=categories)
        return X

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        target_col: str = "target_demand",
        weight_col: str | None = "sample_weight",
        feature_columns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fit P10, P50, and P90 LightGBM quantile models using chronological splits."""
        if feature_columns is not None:
            self.feature_columns = list(feature_columns)

        self._fit_categorical_schema(train_df)
        X_train = self._prepare_matrix(train_df)
        y_train = train_df[target_col].to_numpy(dtype=np.float64)
        w_train = (
            train_df[weight_col].to_numpy(dtype=np.float64)
            if weight_col and weight_col in train_df.columns
            else None
        )

        cat_cols = [col for col in self.categorical_categories if col in self.feature_columns]
        train_dataset = lgb.Dataset(
            X_train,
            label=y_train,
            weight=w_train,
            categorical_feature=cat_cols,
            free_raw_data=False,
        )

        val_dataset: lgb.Dataset | None = None
        if val_df is not None and not val_df.empty:
            X_val = self._prepare_matrix(val_df)
            y_val = val_df[target_col].to_numpy(dtype=np.float64)
            val_dataset = lgb.Dataset(
                X_val,
                label=y_val,
                reference=train_dataset,
                categorical_feature=cat_cols,
                free_raw_data=False,
            )

        self.models = {}
        self.best_iterations = {}

        for q in self.config.quantiles:
            params: dict[str, Any] = {
                "objective": "quantile",
                "alpha": q,
                "metric": "quantile",
                "learning_rate": self.config.learning_rate,
                "num_leaves": self.config.num_leaves,
                "min_data_in_leaf": self.config.min_child_samples,
                "bagging_fraction": self.config.subsample,
                "bagging_freq": 1,
                "feature_fraction": self.config.colsample_bytree,
                "seed": self.config.random_seed,
                "deterministic": True,
                "num_threads": -1,
                "verbosity": -1,
            }

            if val_dataset is not None:
                booster = lgb.train(
                    params=params,
                    train_set=train_dataset,
                    num_boost_round=self.config.n_estimators,
                    valid_sets=[val_dataset],
                    valid_names=["val"],
                    callbacks=[lgb.early_stopping(stopping_rounds=self.config.early_stopping_rounds, verbose=False)],
                )
                best_iter = int(booster.best_iteration or self.config.n_estimators)
            else:
                booster = lgb.train(
                    params=params,
                    train_set=train_dataset,
                    num_boost_round=self.config.n_estimators,
                )
                best_iter = int(self.config.n_estimators)

            self.models[q] = booster
            self.best_iterations[q] = best_iter

        self.trained_at = datetime.now(timezone.utc).isoformat()
        return {"best_iterations": self.best_iterations, "trained_at": self.trained_at}

    def predict_quantiles(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Predict non-negative, monotonically ordered P10, P50, and P90 demand."""
        if set(self.models.keys()) != set(self.config.quantiles):
            raise RuntimeError("Quantile models are not fitted yet. Train or load artifacts first.")

        X = self._prepare_matrix(features_df)
        raw_preds = []
        for q in sorted(self.config.quantiles):
            best_iter = self.best_iterations.get(q)
            preds = self.models[q].predict(X, num_iteration=best_iter)
            raw_preds.append(np.maximum(np.asarray(preds, dtype=np.float64), 0.0))

        stacked = np.column_stack(raw_preds)
        crossing_repairs = int(np.sum((stacked[:, 0] > stacked[:, 1]) | (stacked[:, 1] > stacked[:, 2])))
        ordered = np.sort(stacked, axis=1)

        out = pd.DataFrame(
            {
                "p10_demand": np.round(ordered[:, 0], 2),
                "p50_demand": np.round(ordered[:, 1], 2),
                "p90_demand": np.round(ordered[:, 2], 2),
            },
            index=features_df.index,
        )
        out.attrs["crossing_repairs"] = crossing_repairs
        return out

    @staticmethod
    def _model_filename(quantile: float) -> str:
        return f"quantile_p{int(round(quantile * 100)):02d}.txt.lgbm"

    def save(self, artifact_dir: Path) -> Path:
        """Persist LightGBM Booster models and categorical metadata to disk."""
        target_dir = Path(artifact_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        model_files: dict[str, str] = {}
        for q, booster in self.models.items():
            filename = self._model_filename(q)
            booster.save_model(str(target_dir / filename), num_iteration=self.best_iterations.get(q))
            model_files[str(q)] = filename

        metadata = {
            "config": asdict(self.config),
            "feature_columns": self.feature_columns,
            "categorical_categories": self.categorical_categories,
            "best_iterations": {str(k): v for k, v in self.best_iterations.items()},
            "model_files": model_files,
            "trained_at": self.trained_at,
        }
        meta_path = target_dir / "model_metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return target_dir

    @classmethod
    def load(cls, artifact_dir: Path) -> QuantileLightGBMForecaster:
        """Restore a persisted QuantileLightGBMForecaster from an artifact directory."""
        target_dir = Path(artifact_dir)
        meta_path = target_dir / "model_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Forecasting model metadata missing in {target_dir}")

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg_data = metadata["config"]
        cfg_data["quantiles"] = tuple(cfg_data["quantiles"])
        instance = cls(config=QuantileModelConfig(**cfg_data))
        instance.feature_columns = list(metadata["feature_columns"])
        instance.categorical_categories = dict(metadata["categorical_categories"])
        instance.best_iterations = {float(k): int(v) for k, v in metadata["best_iterations"].items()}
        instance.trained_at = metadata.get("trained_at")

        instance.models = {}
        for q_str, filename in metadata["model_files"].items():
            model_path = target_dir / filename
            if not model_path.exists():
                raise FileNotFoundError(f"Missing LightGBM model file: {model_path}")
            instance.models[float(q_str)] = lgb.Booster(model_file=str(model_path))
        return instance
