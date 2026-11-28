"""Page configuration and role-aware store-owner sidebar navigation."""

from __future__ import annotations

import html
import streamlit as st

from config.settings import Settings
from dashboard.auth import SELECTED_STORE_STATE_KEY, UserSession, logout_user
from dashboard.styles import BG_CARD, BORDER_CARD, COLOR_GREEN, TEXT_PRIMARY, TEXT_SECONDARY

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
    """Apply Streamlit page title, icon, and wide SaaS layout."""
    st.set_page_config(
        page_title=app_name,
        page_icon="🥬",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def render_sidebar(
    settings: Settings,
    active_horizon_days: int = 7,
    store_options: dict[str, str | None] | None = None,
    user: UserSession | None = None,
    alert_counts: dict[str, int] | None = None,
    pending_users_count: int = 0,
) -> tuple[str, str | None, int] | str:
    """Render clean, role-aware store-owner navigation, user badge, and store controls."""
    available_pages = (
        ADMIN_NAVIGATION_PAGES if (user is not None and user.is_admin) else NAVIGATION_PAGES
    )

    with st.sidebar:
        st.markdown("### 🥬 Zero-Waste Grocery")
        st.caption("Smart Store Assistant • Mysuru")

        if user is not None:
            role_tag = "Administrator" if user.is_admin else "Store Manager"
            scope_tag = (
                "All 6 Mysuru Stores"
                if user.is_admin
                else (user.assigned_store_name or user.assigned_store_id or "Assigned Store")
            )
            st.markdown(
                f"""
                <div style="
                    background-color:{BG_CARD};
                    border:1px solid {BORDER_CARD};
                    border-left:3px solid {COLOR_GREEN};
                    border-radius:10px;
                    padding:10px 12px;
                    margin-bottom:8px;
                ">
                    <div style="font-size:0.88rem;font-weight:700;color:{TEXT_PRIMARY};">
                        {html.escape(user.display_name)}
                    </div>
                    <div style="font-size:0.78rem;color:{TEXT_SECONDARY};margin-top:2px;">
                        {html.escape(role_tag)} • {html.escape(scope_tag)}
                    </div>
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
        st.markdown(
            f"Forecast Horizon: **{int(active_horizon_days)} days**  \n"
            f"Smart Assistant: **{assistant_state}**"
        )

    if store_options is not None:
        return selected_page, selected_store_id, lookahead_days
    return selected_page
