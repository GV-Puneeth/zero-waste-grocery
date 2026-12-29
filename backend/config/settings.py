"""Centralized typed configuration management."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - allows inspecting config without optional deps
    load_dotenv = None


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_path(raw_value: str, base_dir: Path) -> Path:
    """Resolve a path relative to project root when not absolute."""
    candidate = Path(raw_value)
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _env_int(name: str, default: int) -> int:
    """Parse an integer environment variable with fallback."""
    value = os.getenv(name)
    return int(value) if value is not None and value.strip() != "" else default


def _env_float(name: str, default: float) -> float:
    """Parse a float environment variable with fallback."""
    value = os.getenv(name)
    return float(value) if value is not None and value.strip() != "" else default


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable with fallback."""
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    """General application runtime metadata."""

    name: str
    env: str
    log_level: str


@dataclass(frozen=True)
class PathConfig:
    """Filesystem directory configuration."""

    project_root: Path
    storage_dir: Path
    data_dir: Path
    model_dir: Path


@dataclass(frozen=True)
class DatabaseConfig:
    """SQLite database configuration."""

    sqlite_path: Path


@dataclass(frozen=True)
class GeminiConfig:
    """Google Gemini API configuration for agent reasoning."""

    api_key: str
    model: str
    temperature: float

    @property
    def is_configured(self) -> bool:
        """Return True when a non-placeholder Gemini API key is present."""
        return bool(self.api_key and self.api_key != "your_gemini_api_key_here")


@dataclass(frozen=True)
class ForecastConfig:
    """LightGBM demand forecasting configuration."""

    horizon_days: int
    learning_rate: float
    num_leaves: int
    n_estimators: int
    random_seed: int


@dataclass(frozen=True)
class RiskConfig:
    """Thresholds controlling spoilage and waste risk classification."""

    medium_threshold: float
    high_threshold: float
    critical_threshold: float
    expiry_lookahead_days: int


@dataclass(frozen=True)
class DemoAuthConfig:
    """Server-side demo quick-login configuration (never exposed as plaintext in UI)."""

    enabled: bool
    admin_username: str
    admin_password: str
    demo_user_username: str
    demo_user_password: str
    demo_user_store_id: str


@dataclass(frozen=True)
class Settings:
    """Root application settings container."""

    app: AppConfig
    paths: PathConfig
    database: DatabaseConfig
    gemini: GeminiConfig
    forecast: ForecastConfig
    risk: RiskConfig
    demo_auth: DemoAuthConfig


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache environment-backed application settings."""
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")

    storage_dir = _resolve_path(os.getenv("STORAGE_DIR", "./storage"), PROJECT_ROOT)
    data_dir = _resolve_path(os.getenv("DATA_DIR", "./storage/data"), PROJECT_ROOT)
    model_dir = _resolve_path(os.getenv("MODEL_DIR", "./storage/models"), PROJECT_ROOT)
    sqlite_path = _resolve_path(
        os.getenv("SQLITE_DB_PATH", "./storage/zero_waste.db"),
        PROJECT_ROOT,
    )

    app_env = os.getenv("APP_ENV", "development").strip()
    is_production = app_env.lower() == "production"
    demo_enabled = False if is_production else _env_bool("DEMO_AUTH_ENABLED", True)
    demo_admin_pwd = (
        ""
        if is_production
        else (
            os.getenv("DEMO_ADMIN_PASSWORD")
            or os.getenv("ZW_ADMIN_PASSWORD")
            or "ZW_Admin#2026"
        )
    )
    demo_user_pwd = (
        ""
        if is_production
        else (
            os.getenv("DEMO_USER_PASSWORD")
            or os.getenv("ZW_DEMO_USER_PASSWORD")
            or "ZW_DemoCentral#2026"
        )
    )

    return Settings(
        app=AppConfig(
            name=os.getenv("APP_NAME", "Zero-Waste Grocery"),
            env=app_env,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        ),
        paths=PathConfig(
            project_root=PROJECT_ROOT,
            storage_dir=storage_dir,
            data_dir=data_dir,
            model_dir=model_dir,
        ),
        database=DatabaseConfig(sqlite_path=sqlite_path),
        gemini=GeminiConfig(
            api_key=os.getenv("GEMINI_API_KEY", ""),
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            temperature=_env_float("GEMINI_TEMPERATURE", 0.2),
        ),
        forecast=ForecastConfig(
            horizon_days=_env_int("FORECAST_HORIZON_DAYS", 14),
            learning_rate=_env_float("LGBM_LEARNING_RATE", 0.05),
            num_leaves=_env_int("LGBM_NUM_LEAVES", 31),
            n_estimators=_env_int("LGBM_N_ESTIMATORS", 300),
            random_seed=_env_int("RANDOM_SEED", 42),
        ),
        risk=RiskConfig(
            medium_threshold=_env_float("RISK_MEDIUM_THRESHOLD", 0.40),
            high_threshold=_env_float("RISK_HIGH_THRESHOLD", 0.70),
            critical_threshold=_env_float("RISK_CRITICAL_THRESHOLD", 0.85),
            expiry_lookahead_days=_env_int("EXPIRY_LOOKAHEAD_DAYS", 7),
        ),
        demo_auth=DemoAuthConfig(
            enabled=demo_enabled,
            admin_username=os.getenv("DEMO_ADMIN_USERNAME", "admin").strip().lower(),
            admin_password=demo_admin_pwd,
            demo_user_username=os.getenv("DEMO_USER_USERNAME", "demo_mysuru_central").strip().lower(),
            demo_user_password=demo_user_pwd,
            demo_user_store_id=os.getenv("DEMO_USER_STORE_ID", "STR-01").strip() or "STR-01",
        ),
    )
