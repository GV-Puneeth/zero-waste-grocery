"""Streamlit dashboard presentation layer."""

from __future__ import annotations

from typing import Any


def render_dashboard(*args: Any, **kwargs: Any) -> Any:
    """Delegate dynamically to `dashboard.views.render_dashboard` to avoid stale module bindings."""
    from dashboard.views import render_dashboard as _render_dashboard

    return _render_dashboard(*args, **kwargs)


__all__ = ["render_dashboard"]
