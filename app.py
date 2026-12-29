"""Streamlit application entrypoint for Zero-Waste Grocery."""

from __future__ import annotations

import path_setup  # noqa: F401 - Registers frontend/, backend/, and tools/ on sys.path

from config import configure_logging, get_settings
from dashboard.views import render_dashboard
from database import DatabaseConnection, initialize_database


def main() -> None:
    """Initialize runtime configuration, local database schema, and dashboard UI."""
    settings = get_settings()
    logger = configure_logging(settings.app.log_level)
    logger.debug("Starting %s in %s mode", settings.app.name, settings.app.env)

    db = DatabaseConnection(settings.database.sqlite_path)
    initialize_database(db)

    render_dashboard(settings)


if __name__ == "__main__":
    main()
