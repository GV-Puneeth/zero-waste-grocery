"""Page configuration and sidebar navigation for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from config.settings import Settings

NAVIGATION_PAGES: tuple[str, ...] = (
    "Overview",
    "Demand Forecasting",
    "Spoilage Risk",
    "Agent Decisions",
    "Evaluation",
)


def configure_page(app_name: str) -> None:
    """Apply Streamlit page title, icon, and wide layout."""
    st.set_page_config(
        page_title=app_name,
        page_icon="🥬",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def render_sidebar(settings: Settings, active_horizon_days: int = 7) -> str:
    """Render navigation and runtime configuration status in the sidebar."""
    with st.sidebar:
        st.title(settings.app.name)
        st.caption(f"Environment: `{settings.app.env}`")

        selected_page = st.radio("Navigation", options=NAVIGATION_PAGES, index=0)

        st.divider()
        st.subheader("System Status")
        gemini_status = "Configured" if settings.gemini.is_configured else "Not configured"
        st.write(f"- **Gemini Model:** `{settings.gemini.model}` ({gemini_status})")
        st.write(f"- **Forecast Horizon:** `{int(active_horizon_days)} days`")
        st.write(f"- **SQLite DB:** `{settings.database.sqlite_path.name}`")

    return selected_page
