"""Page configuration and role-aware store-owner sidebar navigation with Light/Dark theme switcher."""

from __future__ import annotations

import html
from pathlib import Path
import streamlit as st

from config.settings import Settings
from dashboard.auth import SELECTED_STORE_STATE_KEY, UserSession, logout_user
from dashboard.styles import get_active_theme, get_brand_logo_html, render_theme_switcher

_PAGE_ICON_PATH = Path(__file__).resolve().parent / "assets" / "logo.svg"

NAVIGATION_PAGES: tuple[str, ...] = (
    "Overview",
    "Alerts & Notifications",
    "Demand & Stock",
    "Prevent Food Waste",
    "AI Recommendations",
    "Performance",
)

ADMIN_NAVIGATION_PAGES: tuple[str, ...] = (
    *NAVIGATION_PAGES,
    "User Management",
)

_NAV_ICONS: dict[str, str] = {
    "Overview": "🏠  Overview",
    "Alerts & Notifications": "🔔  Alerts & Notifications",
    "Demand & Stock": "📈  Demand & Stock",
    "Prevent Food Waste": "🥬  Prevent Food Waste",
    "AI Recommendations": "✅  AI Recommendations",
    "Performance": "📊  Performance",
    "User Management": "👥  User Management",
}


def configure_page(app_name: str) -> None:
    """Apply Streamlit page title, custom project logo, and wide SaaS layout."""
    page_icon = str(_PAGE_ICON_PATH) if _PAGE_ICON_PATH.exists() else "🥬"
    st.set_page_config(
        page_title=app_name,
        page_icon=page_icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    if _PAGE_ICON_PATH.exists() and hasattr(st, "logo"):
        st.logo(str(_PAGE_ICON_PATH), size="medium")


def render_sidebar(
    settings: Settings,
    active_horizon_days: int = 7,
    store_options: dict[str, str | None] | None = None,
    user: UserSession | None = None,
    alert_counts: dict[str, int] | None = None,
    pending_users_count: int = 0,
) -> tuple[str, str | None, int] | str:
    """Render clean, theme-adaptive store-owner navigation, appearance toggle, user badge, and store controls."""
    available_pages = (
        ADMIN_NAVIGATION_PAGES if (user is not None and user.is_admin) else NAVIGATION_PAGES
    )

    with st.sidebar:
        logo_html = get_brand_logo_html(size=36)
        st.markdown(
            "\n".join(
                [
                    '<div class="zw-sidebar-brand">',
                    f'<div class="zw-sidebar-brand-icon">{logo_html}</div>',
                    "<div>",
                    '<div class="zw-sidebar-brand-title">Zero-Waste Grocery</div>',
                    '<div class="zw-sidebar-brand-sub">Mysuru Retail Intelligence</div>',
                    "</div>",
                    "</div>",
                ]
            ),
            unsafe_allow_html=True,
        )

        render_theme_switcher(location="sidebar")

        if user is not None:
            role_tag = "Administrator" if user.is_admin else "Store Manager"
            scope_tag = (
                "All 6 Mysuru Stores"
                if user.is_admin
                else (user.assigned_store_name or user.assigned_store_id or "Assigned Store")
            )
            st.markdown(
                f"""
                <div class="zw-sidebar-profile">
                    <div class="zw-sidebar-profile-name">{html.escape(user.display_name)}</div>
                    <div class="zw-sidebar-profile-role">{html.escape(role_tag)} • {html.escape(scope_tag)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Sign Out", key="sidebar_sign_out", use_container_width=True):
                logout_user()
                st.rerun()

        if (
            "zw_active_page" not in st.session_state
            or st.session_state["zw_active_page"] not in available_pages
        ):
            st.session_state["zw_active_page"] = available_pages[0]

        def _format_nav(page: str) -> str:
            base = _NAV_ICONS.get(page, page)
            if page == "Alerts & Notifications" and alert_counts is not None:
                total_a = int(alert_counts.get("total", 0))
                if total_a > 0:
                    return f"{base} ({total_a})"
            if page == "User Management" and pending_users_count > 0:
                return f"{base} ({int(pending_users_count)})"
            return base

        selected_page = st.radio(
            "Menu",
            options=available_pages,
            key="zw_active_page",
            format_func=_format_nav,
            label_visibility="collapsed",
        )

        selected_store_id: str | None = None
        lookahead_days: int = 3
        if store_options is not None:
            st.divider()
            st.markdown("**Store Scope**")
            if user is not None and not user.is_admin:
                selected_store_id = user.assigned_store_id
                locked_name = user.assigned_store_name or user.assigned_store_id or "Assigned Store"
                st.markdown(
                    f'<span class="zw-badge zw-badge-green">🔒 {html.escape(locked_name)}</span>',
                    unsafe_allow_html=True,
                )
                st.caption("Your account displays data for your assigned store only.")
            else:
                id_to_label = {sid: label for label, sid in store_options.items()}
                current_sid = st.session_state.get(SELECTED_STORE_STATE_KEY)
                expected_label = id_to_label.get(current_sid, next(iter(store_options.keys())))
                if (
                    "zw_sidebar_store_select" not in st.session_state
                    or st.session_state["zw_sidebar_store_select"] not in store_options
                ):
                    st.session_state["zw_sidebar_store_select"] = expected_label

                def _on_sidebar_store_change() -> None:
                    chosen_lbl = st.session_state["zw_sidebar_store_select"]
                    chosen_sid = store_options.get(chosen_lbl)
                    st.session_state[SELECTED_STORE_STATE_KEY] = chosen_sid
                    st.session_state["zw_overview_store_select"] = chosen_lbl

                selected_store_label = st.selectbox(
                    "Choose Store",
                    options=list(store_options.keys()),
                    key="zw_sidebar_store_select",
                    on_change=_on_sidebar_store_change,
                )
                selected_store_id = store_options[selected_store_label]
                st.session_state[SELECTED_STORE_STATE_KEY] = selected_store_id

            lookahead_days = st.slider(
                "Expiry Alert Window (days)",
                min_value=1,
                max_value=14,
                value=3,
                key="zw_lookahead_days",
            )

        st.divider()
        assistant_state = "Active" if settings.gemini.is_configured else "Standard Mode"
        theme_badge = "Dark" if get_active_theme() == "dark" else "Light"
        st.markdown(
            f"""
            <div class="zw-sidebar-meta">
                <div>📅 Forecast Horizon: <strong>{int(active_horizon_days)} days</strong></div>
                <div>🤖 Smart Assistant: <strong>{html.escape(assistant_state)}</strong></div>
                <div>🎨 Theme: <strong>{theme_badge} Mode</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if store_options is not None:
        return selected_page, selected_store_id, lookahead_days
    return selected_page
