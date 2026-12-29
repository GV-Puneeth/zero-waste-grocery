"""Structured logging configuration."""

from __future__ import annotations

import logging
import sys


LOGGER_NAMESPACE = "zero_waste_grocery"


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure and return the application root logger without duplicate handlers."""
    logger = logging.getLogger(LOGGER_NAMESPACE)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    logger.propagate = False
    return logger
