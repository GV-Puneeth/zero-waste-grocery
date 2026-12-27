"""Secure role-based authentication, signed 8h session expiry, rate limiting, and store user registration."""

from __future__ import annotations

import hashlib
import hmac
import html
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Any

import streamlit as st

from config.settings import Settings, get_settings
from data.products import MYSURU_STORES
from dashboard.styles import THEME_STATE_KEY, get_brand_logo_html, render_theme_switcher
from database.connection import DatabaseConnection
from database.db import (
    authenticate_user_with_status,
    get_active_user_by_username,
    load_stores_df,
    register_store_user,
)

AUTH_SESSION_KEY = "zw_auth_session"
SELECTED_STORE_STATE_KEY = "zw_selected_store_id"

# 8-hour session lifetime (28,800 seconds) + small clock-skew tolerance.
SESSION_TTL_SECONDS: int = 8 * 60 * 60
_MAX_CLOCK_SKEW_SECONDS: int = 60

# Basic failed-login rate limiting (sliding window per normalized username).
MAX_FAILED_LOGIN_ATTEMPTS: int = 5
LOGIN_RATE_LIMIT_WINDOW_SECONDS: int = 300
_MAX_TRACKED_LOGIN_BUCKETS: int = 1024
_LOGIN_RATE_LOCK = threading.RLock()
_FAILED_LOGIN_ATTEMPTS: dict[str, list[float]] = {}

# Application-owned session state prefixes cleared on logout (never touches Streamlit internals).
_APP_STATE_PREFIXES: tuple[str, ...] = (
    "zw_",
    "login_",
    "reg_",
    "recs_",
    "alerts_",
    "demand_",
    "waste_",
    "perf_",
    "users_",
)

# Fallback per-process secret when AUTH_SESSION_SECRET is not set in Cloud environment.
_PROCESS_SESSION_SECRET: bytes = secrets.token_bytes(32)


def _get_session_secret() -> bytes:
    """Return configured Cloud session secret if present, else per-process random secret."""
    configured = os.getenv("AUTH_SESSION_SECRET", "").strip()
    if configured and configured != "replace_with_random_secret_in_cloud":
        return configured.encode("utf-8")
    return _PROCESS_SESSION_SECRET


@dataclass(frozen=True)
class UserSession:
    """Verified authenticated user context hydrated from SQLite."""

    user_id: int
    username: str
    display_name: str
    role: str  # 'admin' | 'store_user'
    assigned_store_id: str | None
    assigned_store_name: str | None
    token: str
    issued_at: int = 0

    @property
    def is_admin(self) -> bool:
        """Return True when the user holds network-wide Admin privileges."""
        return self.role == "admin"

    @property
    def role_badge_label(self) -> str:
        """Human-friendly role label for store managers and administrators."""
        return (
            "Admin • All 6 Stores"
            if self.is_admin
            else f"Store User • {self.assigned_store_name or self.assigned_store_id}"
        )


def _sign_session_payload(
    username: str,
    role: str,
    assigned_store_id: str | None,
    issued_at: int,
) -> str:
    """Sign `(username, role, assigned_store_id, issued_at)` with HMAC-SHA256 and embed `issued_at`."""
    issued_ts = int(issued_at)
    payload = f"{username.lower()}|{role}|{assigned_store_id or '*'}|{issued_ts}"
    digest = hmac.new(_get_session_secret(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{issued_ts}.{digest}"


def build_user_session(user_record: dict[str, Any], *, issued_at: int | None = None) -> UserSession:
    """Construct a signed UserSession with a verified `issued_at` Unix timestamp."""
    username = str(user_record["username"]).strip().lower()
    role = str(user_record["role"]).strip().lower()
    assigned_store_id = (
        str(user_record["assigned_store_id"]).strip()
        if user_record.get("assigned_store_id")
        else None
    )
    assigned_store_name = (
        str(user_record["assigned_store_name"]).strip()
        if user_record.get("assigned_store_name")
        else None
    )
    issued_ts = int(time.time()) if issued_at is None else int(issued_at)
    token = _sign_session_payload(username, role, assigned_store_id, issued_ts)
    return UserSession(
        user_id=int(user_record["user_id"]),
        username=username,
        display_name=str(user_record["display_name"]),
        role=role,
        assigned_store_id=assigned_store_id,
        assigned_store_name=assigned_store_name,
        token=token,
        issued_at=issued_ts,
    )


def _persist_session_state(session: UserSession) -> None:
    st.session_state[AUTH_SESSION_KEY] = {
        "username": session.username,
        "role": session.role,
        "assigned_store_id": session.assigned_store_id,
        "issued_at": session.issued_at,
        "token": session.token,
    }
    st.session_state[SELECTED_STORE_STATE_KEY] = (
        None if session.is_admin else session.assigned_store_id
    )


def _normalize_login_bucket(username: str) -> str:
    return (username or "").strip().lower() or "<empty>"


def reset_login_rate_limiter() -> None:
    """Clear all in-memory failed-login rate-limit counters."""
    with _LOGIN_RATE_LOCK:
        _FAILED_LOGIN_ATTEMPTS.clear()


def is_login_rate_limited(username: str, *, now_ts: float | None = None) -> bool:
    """Return True if `username` has reached MAX_FAILED_LOGIN_ATTEMPTS within the lockout window."""
    bucket = _normalize_login_bucket(username)
    current = time.time() if now_ts is None else float(now_ts)
    cutoff = current - LOGIN_RATE_LIMIT_WINDOW_SECONDS
    with _LOGIN_RATE_LOCK:
        attempts = [ts for ts in _FAILED_LOGIN_ATTEMPTS.get(bucket, []) if ts >= cutoff]
        if attempts:
            _FAILED_LOGIN_ATTEMPTS[bucket] = attempts
        else:
            _FAILED_LOGIN_ATTEMPTS.pop(bucket, None)
        return len(attempts) >= MAX_FAILED_LOGIN_ATTEMPTS


def _record_failed_login(username: str, *, now_ts: float | None = None) -> None:
    bucket = _normalize_login_bucket(username)
    current = time.time() if now_ts is None else float(now_ts)
    cutoff = current - LOGIN_RATE_LIMIT_WINDOW_SECONDS
    with _LOGIN_RATE_LOCK:
        if len(_FAILED_LOGIN_ATTEMPTS) >= _MAX_TRACKED_LOGIN_BUCKETS and bucket not in _FAILED_LOGIN_ATTEMPTS:
            # Prune expired buckets first; evict oldest bucket if still full
            for key in list(_FAILED_LOGIN_ATTEMPTS.keys()):
                pruned = [ts for ts in _FAILED_LOGIN_ATTEMPTS[key] if ts >= cutoff]
                if pruned:
                    _FAILED_LOGIN_ATTEMPTS[key] = pruned
                else:
                    _FAILED_LOGIN_ATTEMPTS.pop(key, None)
            if len(_FAILED_LOGIN_ATTEMPTS) >= _MAX_TRACKED_LOGIN_BUCKETS:
                oldest_key = next(iter(_FAILED_LOGIN_ATTEMPTS))
                _FAILED_LOGIN_ATTEMPTS.pop(oldest_key, None)
        recent = [ts for ts in _FAILED_LOGIN_ATTEMPTS.get(bucket, []) if ts >= cutoff]
        recent.append(current)
        _FAILED_LOGIN_ATTEMPTS[bucket] = recent


def _clear_failed_logins(username: str) -> None:
    bucket = _normalize_login_bucket(username)
    with _LOGIN_RATE_LOCK:
        _FAILED_LOGIN_ATTEMPTS.pop(bucket, None)


def login_user_with_status(
    db: DatabaseConnection,
    username: str,
    password: str,
    *,
    now_ts: float | None = None,
) -> tuple[UserSession | None, str]:
    """Authenticate against PBKDF2 hash with failed-attempt rate limiting and pending/rejected guards."""
    if is_login_rate_limited(username, now_ts=now_ts):
        return None, "rate_limited"

    record, status_code = authenticate_user_with_status(db, username=username, password=password)
    if status_code != "ok" or record is None:
        if status_code == "invalid_credentials":
            _record_failed_login(username, now_ts=now_ts)
        return None, status_code

    _clear_failed_logins(username)
    issued_ts = int(time.time()) if now_ts is None else int(now_ts)
    session = build_user_session(record, issued_at=issued_ts)
    _persist_session_state(session)
    return session, "ok"


def login_user(db: DatabaseConnection, username: str, password: str) -> UserSession | None:
    """Authenticate username/password against SQLite and persist signed session state."""
    session, status_code = login_user_with_status(db, username=username, password=password)
    return session if status_code == "ok" else None


def login_demo_admin(db: DatabaseConnection, settings: Settings) -> UserSession | None:
    """Perform server-side one-click demo Admin authentication without exposing credentials in UI."""
    if not settings.demo_auth.enabled:
        return None
    return login_user(
        db,
        username=settings.demo_auth.admin_username,
        password=settings.demo_auth.admin_password,
    )


def login_demo_store_user(db: DatabaseConnection, settings: Settings) -> UserSession | None:
    """Perform server-side one-click Demo Store User login (assigned to Mysuru Central)."""
    if not settings.demo_auth.enabled:
        return None
    return login_user(
        db,
        username=settings.demo_auth.demo_user_username,
        password=settings.demo_auth.demo_user_password,
    )


def logout_user() -> None:
    """Clear application-owned authentication, registration, filter, and form state safely.

    Never invokes `st.session_state.clear()` so Streamlit's internal framework keys and
    the user's selected UI theme (`ui_theme_mode`) remain intact.
    """
    existing_keys = list(st.session_state.keys())
    for key in existing_keys:
        key_str = str(key)
        if key_str.startswith(("_", "$$", "FormSubmitter:", "theme_toggle_")) or key_str == THEME_STATE_KEY:
            continue
        if key_str in {AUTH_SESSION_KEY, SELECTED_STORE_STATE_KEY} or key_str.startswith(
            _APP_STATE_PREFIXES
        ):
            try:
                st.session_state.pop(key, None)
            except Exception:
                pass


def get_authenticated_user(
    db: DatabaseConnection,
    *,
    now_ts: float | None = None,
) -> UserSession | None:
    """Validate signed session token, 8-hour TTL expiry, and active SQLite user status on every request."""
    raw = st.session_state.get(AUTH_SESSION_KEY)
    if not isinstance(raw, dict):
        return None

    username = str(raw.get("username") or "").strip().lower()
    token = str(raw.get("token") or "").strip()
    if not username or "." not in token:
        logout_user()
        return None

    issued_part, _, sig_part = token.partition(".")
    if not issued_part or not sig_part:
        logout_user()
        return None
    try:
        token_issued_at = int(issued_part)
    except ValueError:
        logout_user()
        return None

    if "issued_at" in raw and raw.get("issued_at") is not None:
        try:
            if int(raw["issued_at"]) != token_issued_at:
                logout_user()
                return None
        except (TypeError, ValueError):
            logout_user()
            return None

    db_record = get_active_user_by_username(db, username)
    if db_record is None:
        logout_user()
        return None

    authoritative_role = str(db_record["role"]).strip().lower()
    authoritative_store = (
        str(db_record["assigned_store_id"]).strip()
        if db_record.get("assigned_store_id")
        else None
    )
    expected_token = _sign_session_payload(
        username,
        authoritative_role,
        authoritative_store,
        token_issued_at,
    )
    if not hmac.compare_digest(token, expected_token):
        logout_user()
        return None

    current_ts = time.time() if now_ts is None else float(now_ts)
    age_seconds = current_ts - float(token_issued_at)
    if age_seconds > SESSION_TTL_SECONDS or age_seconds < -_MAX_CLOCK_SKEW_SECONDS:
        logout_user()
        return None

    return build_user_session(db_record, issued_at=token_issued_at)


def resolve_authorized_store_id(
    user: UserSession,
    requested_store_id: str | None = None,
    valid_store_ids: set[str] | None = None,
) -> str | None:
    """Enforce role-based store scoping before any database query executes.

    - Admin: may access `None` (All 6 Mysuru Stores) or any valid individual `store_id`.
    - Store User: strictly locked to `user.assigned_store_id`; any other request is ignored.
    """
    if not user.is_admin:
        if not user.assigned_store_id:
            raise PermissionError("Store user account does not have an assigned store.")
        return user.assigned_store_id

    if requested_store_id is None or str(requested_store_id).strip() == "":
        return None
    cleaned = str(requested_store_id).strip()
    if valid_store_ids is not None and cleaned not in valid_store_ids:
        return None
    return cleaned


def _load_registration_store_options(db: DatabaseConnection) -> dict[str, str]:
    """Return `{store_name: store_id}` for the 6 Mysuru stores."""
    stores_df = load_stores_df(db)
    if not stores_df.empty:
        return {str(r["store_name"]): str(r["store_id"]) for _, r in stores_df.iterrows()}
    return {s.store_name: s.store_id for s in MYSURU_STORES}


def render_login_screen(db: DatabaseConnection, settings: Settings | str) -> None:
    """Render polished, compact Light/Dark SaaS authentication portal with unclipped theme switcher."""
    resolved_settings = settings if isinstance(settings, Settings) else get_settings()
    safe_app = html.escape(resolved_settings.app.name if isinstance(settings, Settings) else str(settings))

    _, center_col, _ = st.columns([0.85, 2.3, 0.85])
    with center_col:
        pill_col, toggle_col = st.columns([1.45, 1.0], vertical_alignment="center")
        with pill_col:
            st.markdown(
                '<div class="zw-auth-topbar-pill">'
                '<span class="zw-badge zw-badge-green">🌱 Mysuru Perishables Intelligence</span>'
                "</div>",
                unsafe_allow_html=True,
            )
        with toggle_col:
            st.markdown('<span id="zw-login-toggle-anchor"></span>', unsafe_allow_html=True)
            render_theme_switcher(location="login")

        hero_logo_html = get_brand_logo_html(size=36)
        st.markdown(
            "\n".join(
                [
                    '<div class="zw-auth-hero">',
                    f'<div class="zw-auth-hero-title"><span class="zw-brand-logo-wrap">{hero_logo_html}</span><span>{safe_app}</span></div>',
                    '<div class="zw-auth-hero-sub">',
                    "Keep shelves fresh, prevent food waste before expiry, and protect daily profit across Mysuru grocery stores.",
                    "</div>",
                    "</div>",
                ]
            ),
            unsafe_allow_html=True,
        )

        # --- 1. Server-Side One-Click Quick Demo Access (No Passwords Exposed in UI) ---
        if resolved_settings.demo_auth.enabled:
            st.markdown(
                """
                <div class="zw-auth-demo-box">
                    <div class="zw-card-header">
                        <span class="zw-card-title" style="font-size:0.9rem;">
                            Instant Demo Access
                        </span>
                        <span class="zw-badge zw-badge-green">One-Click Preview</span>
                    </div>
                    <div class="zw-card-body" style="font-size:0.82rem;margin-top:2px;line-height:1.38;">
                        Explore live as a 6-store Administrator or as the Mysuru Central Store Manager.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            q1, q2 = st.columns(2, gap="small")
            with q1:
                if st.button(
                    "⚡ Admin Login",
                    key="quick_admin_login_btn",
                    type="primary",
                    use_container_width=True,
                ):
                    sess = login_demo_admin(db, resolved_settings)
                    if sess is not None:
                        st.rerun()
                    else:
                        st.error("Demo Admin account is currently unavailable.")
                st.markdown(
                    '<div class="zw-auth-btn-hint">View &amp; compare all 6 Mysuru stores</div>',
                    unsafe_allow_html=True,
                )
            with q2:
                if st.button(
                    "🏪 Try Demo User",
                    key="quick_demo_user_btn",
                    use_container_width=True,
                ):
                    sess = login_demo_store_user(db, resolved_settings)
                    if sess is not None:
                        st.rerun()
                    else:
                        st.error("Demo Store User account is currently unavailable.")
                st.markdown(
                    '<div class="zw-auth-btn-hint">Explore Mysuru Central dashboard</div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                '<div class="zw-auth-divider"><span>or sign in with account</span></div>',
                unsafe_allow_html=True,
            )

        # --- 2. Standard Sign In & Store User Account Registration ---
        tab_signin, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_signin:
            username_val = st.text_input(
                "Username",
                key="login_username",
                placeholder="Enter your username",
            )
            password_val = st.text_input(
                "Password",
                type="password",
                key="login_password",
                placeholder="Enter your password",
            )

            if st.button("Sign In", key="login_submit", type="primary", use_container_width=True):
                if not username_val.strip() or not password_val:
                    st.error("Please enter both your username and password.")
                else:
                    session, status_code = login_user_with_status(
                        db,
                        username=username_val,
                        password=password_val,
                    )
                    if status_code == "ok" and session is not None:
                        st.rerun()
                    elif status_code == "rate_limited":
                        st.error(
                            "Too many failed sign-in attempts. Please wait 5 minutes before trying again."
                        )
                    elif status_code == "pending":
                        st.warning(
                            "Your account registration is pending administrator approval. "
                            "Please sign in after an Administrator approves your request."
                        )
                    elif status_code == "rejected":
                        st.error(
                            "This account is inactive or its registration request was declined by an administrator."
                        )
                    else:
                        st.error("Invalid username or password. Please try again.")

        with tab_register:
            st.caption(
                "Register as a Mysuru Store Manager. New accounts start in Pending status until approved by an Administrator."
            )
            reg_store_map = _load_registration_store_options(db)

            full_name_val = st.text_input(
                "Full Name",
                key="reg_full_name",
                placeholder="e.g. Ravi Kumar",
            )
            email_val = st.text_input(
                "Email",
                key="reg_email",
                placeholder="e.g. ravi.kumar@store.in",
            )
            reg_user_val = st.text_input(
                "Username",
                key="reg_username",
                placeholder="3–32 lowercase letters, numbers, or underscores",
            )
            selected_store_name = st.selectbox(
                "Store Selection",
                options=list(reg_store_map.keys()),
                key="reg_store_select",
            )
            pw_col1, pw_col2 = st.columns(2)
            with pw_col1:
                reg_pw_val = st.text_input(
                    "Password",
                    type="password",
                    key="reg_password",
                    placeholder="Minimum 8 characters",
                )
            with pw_col2:
                reg_pw_confirm_val = st.text_input(
                    "Confirm Password",
                    type="password",
                    key="reg_confirm_password",
                    placeholder="Re-enter password",
                )

            if st.button(
                "Create Store Account",
                key="reg_submit",
                type="primary",
                use_container_width=True,
            ):
                try:
                    created = register_store_user(
                        db=db,
                        full_name=full_name_val,
                        email=email_val,
                        username=reg_user_val,
                        password=reg_pw_val,
                        confirm_password=reg_pw_confirm_val,
                        assigned_store_id=reg_store_map[selected_store_name],
                    )
                    st.success(
                        f"Registration submitted for @{created['username']} ({selected_store_name})! "
                        "Your account is now Pending Approval by an Administrator."
                    )
                except ValueError as exc:
                    st.error(str(exc))
                except sqlite3.Error:
                    st.error(
                        "Unable to complete registration right now due to a concurrent submission. "
                        "Please verify your username and email and try again."
                    )
