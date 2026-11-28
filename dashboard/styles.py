"""Unified dark SaaS design system, Indian Rupee formatting, and reusable UI components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

# Official Dark Dashboard Palette
BG_MAIN = "#151719"
BG_SIDEBAR = "#1D2024"
BG_CARD = "#252A30"
BORDER_CARD = "#3A4149"
TEXT_PRIMARY = "#FFFFFF"
TEXT_SECONDARY = "#B8C1CC"
COLOR_GREEN = "#36B37E"
COLOR_WARNING = "#F4B942"
COLOR_CRITICAL = "#E05252"
COLOR_INFO = "#5C9CE6"


def format_inr(amount: float | int, decimals: int = 0) -> str:
    """Format a numeric value using standard Indian Rupee grouping (e.g. ₹1,25,400)."""
    val = float(amount or 0.0)
    sign = "-" if val < 0 else ""
    abs_val = abs(val)

    if decimals > 0:
        whole_str, frac_str = f"{abs_val:.{decimals}f}".split(".")
        frac_part = f".{frac_str}"
    else:
        whole_str = str(int(round(abs_val)))
        frac_part = ""

    if len(whole_str) <= 3:
        grouped = whole_str
    else:
        last3 = whole_str[-3:]
        rest = whole_str[:-3]
        pairs: list[str] = []
        while len(rest) > 2:
            pairs.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.append(rest)
        grouped = ",".join(reversed(pairs)) + "," + last3

    return f"{sign}₹{grouped}{frac_part}"


def inject_saas_styles() -> None:
    """Inject cohesive dark-theme CSS across metrics, cards, sidebar, inputs, charts, and tables."""
    st.markdown(
        f"""
        <style>
        /* Page & Header Surfaces */
        .stApp {{
            background-color: {BG_MAIN} !important;
            color: {TEXT_PRIMARY} !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: {BG_MAIN} !important;
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1260px;
        }}

        /* Typography Hierarchy */
        h1, h2, h3, h4, .stSubheader {{
            color: {TEXT_PRIMARY} !important;
            letter-spacing: -0.01em;
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {TEXT_SECONDARY} !important;
            font-size: 0.9rem !important;
        }}

        /* Sidebar Navigation & Filter Controls */
        section[data-testid="stSidebar"] {{
            background-color: {BG_SIDEBAR} !important;
            border-right: 1px solid {BORDER_CARD} !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label {{
            color: {TEXT_PRIMARY} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 6px !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            padding: 9px 12px !important;
            margin: 0 !important;
            transition: background-color 0.12s ease, border-color 0.12s ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: {BG_CARD} !important;
            border-color: {BORDER_CARD} !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: {BG_CARD} !important;
            border: 1px solid {COLOR_GREEN} !important;
            border-left: 4px solid {COLOR_GREEN} !important;
            font-weight: 700 !important;
        }}

        /* Metric Cards — Dark Surface, Bright White Values, Zero Truncation, Uniform Height */
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
            display: flex;
            flex-direction: column;
        }}
        div[data-testid="stMetric"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER_CARD} !important;
            border-radius: 12px !important;
            padding: 16px 18px !important;
            min-height: 118px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-sizing: border-box;
        }}
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] p {{
            color: {TEXT_SECONDARY} !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            line-height: 1.35 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            word-break: break-word !important;
        }}
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {{
            color: {TEXT_PRIMARY} !important;
            font-size: clamp(1.3rem, 1.85vw, 1.75rem) !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            word-break: break-word !important;
        }}
        div[data-testid="stMetricDelta"],
        div[data-testid="stMetricDelta"] > div {{
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }}

        /* Dropdowns, Text Inputs, Expanders, Tabs, and Buttons */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: {BG_CARD} !important;
            border-color: {BORDER_CARD} !important;
            color: {TEXT_PRIMARY} !important;
            border-radius: 10px !important;
        }}
        button[kind="primary"] {{
            background-color: {COLOR_GREEN} !important;
            border: 1px solid {COLOR_GREEN} !important;
            color: #081C12 !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
        }}
        button[kind="primary"] p {{
            color: #081C12 !important;
            font-weight: 700 !important;
        }}
        button[kind="secondary"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER_CARD} !important;
            color: {TEXT_PRIMARY} !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
        }}
        button[kind="secondary"]:hover {{
            border-color: {TEXT_SECONDARY} !important;
        }}
        details[data-testid="stExpander"] {{
            background-color: {BG_SIDEBAR} !important;
            border: 1px solid {BORDER_CARD} !important;
            border-radius: 12px !important;
        }}
        details[data-testid="stExpander"] summary p {{
            color: {TEXT_PRIMARY} !important;
            font-weight: 600 !important;
        }}

        /* Charts & Tables Containers */
        div[data-testid="stPlotlyChart"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER_CARD} !important;
            border-radius: 12px !important;
            padding: 8px 10px !important;
            margin-bottom: 0.75rem !important;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_CARD} !important;
            border-radius: 12px !important;
            overflow: hidden !important;
        }}

        /* Reusable Commercial SaaS Cards */
        .zw-welcome-banner {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER_CARD};
            border-left: 4px solid {COLOR_GREEN};
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 1.25rem;
        }}
        .zw-welcome-title {{
            font-size: 1.3rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            margin: 0 0 4px 0;
        }}
        .zw-welcome-sub {{
            font-size: 0.93rem;
            color: {TEXT_SECONDARY};
            margin: 0;
        }}
        .zw-card {{
            background-color: {BG_CARD};
            border: 1px solid {BORDER_CARD};
            border-radius: 12px;
            padding: 16px 20px;
            margin-bottom: 12px;
            overflow-wrap: break-word;
            word-wrap: break-word;
        }}
        .zw-card-urgent {{
            border-left: 4px solid {COLOR_CRITICAL};
        }}
        .zw-card-warning {{
            border-left: 4px solid {COLOR_WARNING};
        }}
        .zw-card-healthy {{
            border-left: 4px solid {COLOR_GREEN};
        }}
        .zw-card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .zw-card-title {{
            font-size: 1.04rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
        }}
        .zw-card-body {{
            font-size: 0.92rem;
            color: {TEXT_SECONDARY};
            margin-top: 6px;
            line-height: 1.45;
        }}
        .zw-card-action {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {TEXT_PRIMARY};
            margin-top: 6px;
            line-height: 1.45;
        }}
        .zw-card-meta {{
            display: flex;
            gap: 22px;
            flex-wrap: wrap;
            margin-top: 10px;
            font-size: 0.89rem;
            color: {TEXT_SECONDARY};
        }}
        .zw-card-meta strong {{
            color: {TEXT_PRIMARY};
        }}
        .zw-benefit-highlight {{
            color: {COLOR_GREEN};
            font-weight: 700;
        }}
        .zw-stat-value {{
            font-size: 1.4rem;
            font-weight: 800;
            color: {TEXT_PRIMARY};
            margin: 6px 0;
        }}

        /* High-Contrast Status Badges */
        .zw-badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            white-space: nowrap;
        }}
        .zw-badge-red {{
            background: rgba(224, 82, 82, 0.18);
            color: #FF8A8A;
            border: 1px solid rgba(224, 82, 82, 0.50);
        }}
        .zw-badge-amber {{
            background: rgba(244, 185, 66, 0.18);
            color: #FFD166;
            border: 1px solid rgba(244, 185, 66, 0.50);
        }}
        .zw-badge-green {{
            background: rgba(54, 179, 126, 0.18);
            color: #57D9A3;
            border: 1px solid rgba(54, 179, 126, 0.50);
        }}
        .zw-badge-slate {{
            background: {BG_SIDEBAR};
            color: {TEXT_SECONDARY};
            border: 1px solid {BORDER_CARD};
        }}

        /* Empty States */
        .zw-empty-state {{
            background-color: {BG_CARD};
            border: 1px dashed {COLOR_GREEN};
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            margin: 12px 0;
        }}
        .zw-empty-title {{
            font-size: 1.06rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            margin-bottom: 4px;
        }}
        .zw-empty-sub {{
            font-size: 0.91rem;
            color: {TEXT_SECONDARY};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_welcome_banner(
    store_title: str,
    latest_date: str,
    role_label: str | None = None,
) -> None:
    """Render a high-contrast dark welcome banner at the top of the workspace."""
    safe_store = html.escape(store_title)
    safe_date = html.escape(latest_date)
    role_badge = (
        f'<span class="zw-badge zw-badge-green">{html.escape(role_label)}</span>'
        if role_label
        else ""
    )
    st.markdown(
        f"""
        <div class="zw-welcome-banner">
            <div class="zw-card-header">
                <div>
                    <p class="zw-welcome-title">🥬 Zero-Waste Grocery — {safe_store}</p>
                    <p class="zw-welcome-sub">
                        Keep shelves fresh, prevent food waste before expiry, and protect daily store profit.
                    </p>
                </div>
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                    {role_badge}
                    <span class="zw-badge zw-badge-slate">Store Snapshot: {safe_date}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_alert_summary_strip(counts: dict[str, int]) -> None:
    """Render a compact, readable summary bar for the 4 alert categories on Overview."""
    total = int(counts.get("total", 0))
    crit = int(counts.get("critical", 0))
    low_c = int(counts.get("low_inventory", 0))
    exc_c = int(counts.get("excess_inventory", 0))
    exp_c = int(counts.get("near_expiry", 0))
    dem_c = int(counts.get("increasing_demand", 0))

    urgent_cls = "zw-badge-red" if crit > 0 else "zw-badge-green"
    urgent_txt = f"{crit} Urgent Today" if crit > 0 else "0 Urgent"

    st.markdown(
        f"""
        <div class="zw-card" style="padding:14px 18px;margin-bottom:12px;">
            <div class="zw-card-header" style="gap:10px;">
                <div style="font-weight:700;color:{TEXT_PRIMARY};font-size:0.98rem;">
                    🔔 Active Store Alerts ({total})
                </div>
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                    <span class="zw-badge {urgent_cls}">{urgent_txt}</span>
                    <span class="zw-badge zw-badge-slate">🚨 Low Stock: {low_c}</span>
                    <span class="zw-badge zw-badge-slate">📦 Excess Stock: {exc_c}</span>
                    <span class="zw-badge zw-badge-slate">⏰ Near-Expiry: {exp_c}</span>
                    <span class="zw-badge zw-badge-slate">📈 Rising Demand: {dem_c}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_alert_card(
    icon: str,
    headline: str,
    category_label: str,
    severity: str,
    message: str,
    recommended_action: str,
    metric_badge: str,
) -> None:
    """Render an intelligent plain-language alert card in the consistent dark SaaS style."""
    sev_upper = str(severity).upper()
    if sev_upper == "CRITICAL":
        card_cls = "zw-card-urgent"
        sev_badge = '<span class="zw-badge zw-badge-red">Urgent</span>'
    elif sev_upper == "WARNING":
        card_cls = "zw-card-warning"
        sev_badge = '<span class="zw-badge zw-badge-amber">Needs Attention</span>'
    else:
        card_cls = "zw-card-healthy"
        sev_badge = '<span class="zw-badge zw-badge-green">Watch</span>'

    st.markdown(
        f"""
        <div class="zw-card {card_cls}">
            <div class="zw-card-header">
                <div class="zw-card-title">{html.escape(icon)} {html.escape(headline)}</div>
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                    <span class="zw-badge zw-badge-slate">{html.escape(category_label)}</span>
                    <span class="zw-badge zw-badge-slate">{html.escape(metric_badge)}</span>
                    {sev_badge}
                </div>
            </div>
            <div class="zw-card-body">{html.escape(message)}</div>
            <div class="zw-card-action">👉 {html.escape(recommended_action)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_user_registration_card(
    full_name: str,
    username: str,
    email: str,
    store_name: str,
    created_at: str,
    status: str = "PENDING",
) -> None:
    """Render a dark SaaS review card for pending store manager account registrations."""
    status_norm = str(status).upper()
    if status_norm == "PENDING":
        badge = '<span class="zw-badge zw-badge-amber">Pending Approval</span>'
        card_cls = "zw-card-warning"
    elif status_norm == "APPROVED":
        badge = '<span class="zw-badge zw-badge-green">Approved</span>'
        card_cls = "zw-card-healthy"
    else:
        badge = '<span class="zw-badge zw-badge-red">Rejected</span>'
        card_cls = "zw-card-urgent"

    st.markdown(
        f"""
        <div class="zw-card {card_cls}">
            <div class="zw-card-header">
                <div class="zw-card-title">👤 {html.escape(full_name)} (@{html.escape(username)})</div>
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                    <span class="zw-badge zw-badge-slate">🏪 {html.escape(store_name)}</span>
                    {badge}
                </div>
            </div>
            <div class="zw-card-meta">
                <div>✉️ <strong>Email:</strong> {html.escape(email or "—")}</div>
                <div>🕒 <strong>Created:</strong> {html.escape(created_at)}</div>
                <div>🔑 <strong>Role:</strong> Store User</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, subtitle: str) -> None:
    """Render a clear dark-surface empty state when there are no issues."""
    st.markdown(
        f"""
        <div class="zw-empty-state">
            <div class="zw-empty-title">✅ {html.escape(title)}</div>
            <div class="zw-empty-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(level: str) -> str:
    """Map risk tiers to high-contrast Green / Warning / Critical HTML pills."""
    norm = str(level).upper()
    if norm in {"RED", "URGENT", "CRITICAL"}:
        return '<span class="zw-badge zw-badge-red">Urgent</span>'
    if norm in {"ORANGE", "YELLOW", "WARNING", "HIGH", "SOON"}:
        return '<span class="zw-badge zw-badge-amber">Needs Attention</span>'
    return '<span class="zw-badge zw-badge-green">Healthy</span>'


def render_priority_card(
    title_text: str,
    problem_text: str,
    action_text: str,
    is_urgent: bool,
    benefit_inr: float = 0.0,
) -> None:
    """Render a consistent priority issue card on the Overview page."""
    card_cls = "zw-card-urgent" if is_urgent else "zw-card-warning"
    badge_cls = "zw-badge-red" if is_urgent else "zw-badge-amber"
    badge_txt = "Urgent Today" if is_urgent else "Action Needed"
    benefit_pill = (
        f'<span class="zw-badge zw-badge-green">Projected {format_inr(benefit_inr)}</span>'
        if benefit_inr > 0
        else '<span class="zw-badge zw-badge-slate">Stock Protection</span>'
    )
    st.markdown(
        f"""
        <div class="zw-card {card_cls}">
            <div class="zw-card-header">
                <div class="zw-card-title">{html.escape(title_text)}</div>
                <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
                    <span class="zw-badge {badge_cls}">{badge_txt}</span>
                    {benefit_pill}
                </div>
            </div>
            <div class="zw-card-body">{html.escape(problem_text)}</div>
            <div class="zw-card-action">👉 {html.escape(action_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_trend_card(
    product_name: str,
    badge_text: str,
    detail_text: str,
    is_rising: bool,
) -> None:
    """Render a consistent product demand trend card on Demand & Stock."""
    card_cls = "zw-card-healthy" if is_rising else "zw-card-warning"
    badge_cls = "zw-badge-green" if is_rising else "zw-badge-amber"
    st.markdown(
        f"""
        <div class="zw-card {card_cls}">
            <div class="zw-card-header">
                <span class="zw-card-title">{html.escape(product_name)}</span>
                <span class="zw-badge {badge_cls}">{html.escape(badge_text)}</span>
            </div>
            <div class="zw-card-body">{detail_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_card(
    header_title: str,
    category_label: str,
    status: str,
    problem_text: str,
    action_text: str,
    qty_text: str,
    benefit_inr: float,
) -> None:
    """Render an actionable recommendation card with clear hierarchy and dark contrast."""
    status_norm = status.upper()
    if status_norm == "PENDING":
        status_badge = '<span class="zw-badge zw-badge-amber">Waiting for Review</span>'
    elif status_norm == "APPROVED":
        status_badge = '<span class="zw-badge zw-badge-green">Approved</span>'
    else:
        status_badge = '<span class="zw-badge zw-badge-red">Rejected</span>'

    card_border = (
        "zw-card-healthy"
        if status_norm == "APPROVED"
        else ("zw-card-urgent" if benefit_inr >= 250 else ("zw-card-warning" if benefit_inr > 0 else ""))
    )
    benefit_text = format_inr(benefit_inr) if benefit_inr > 0 else "Prevents waste / empty shelf"

    st.markdown(
        f"""
        <div class="zw-card {card_border}">
            <div class="zw-card-header">
                <div class="zw-card-title">{html.escape(header_title)}</div>
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
                    <span class="zw-badge zw-badge-slate">{html.escape(category_label)}</span>
                    {status_badge}
                </div>
            </div>
            <div class="zw-card-body">
                <strong style="color:{TEXT_PRIMARY};">Problem:</strong> {html.escape(problem_text)}
            </div>
            <div class="zw-card-action">
                <strong>Recommended Action:</strong> {html.escape(action_text)}
            </div>
            <div class="zw-card-meta">
                <div>📦 <strong>Quantity:</strong> {html.escape(qty_text)}</div>
                <div>💰 <strong>Projected Benefit:</strong> <span class="zw-benefit-highlight">{html.escape(benefit_text)}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_comparison_card(
    heading: str,
    stat_text: str,
    body_text: str,
    is_positive: bool,
) -> None:
    """Render a side-by-side restocking comparison card on Performance."""
    card_cls = "zw-card-healthy" if is_positive else "zw-card-urgent"
    accent_color = COLOR_GREEN if is_positive else COLOR_CRITICAL
    st.markdown(
        f"""
        <div class="zw-card {card_cls}">
            <div style="font-weight:700;color:{accent_color};font-size:0.98rem;">{html.escape(heading)}</div>
            <div class="zw-stat-value">{html.escape(stat_text)}</div>
            <div class="zw-card-body">{html.escape(body_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def friendly_action_category(action_type: str, agent_role: str = "") -> tuple[str, str]:
    """Translate internal action codes/roles into plain store-owner labels and icons."""
    act = str(action_type).upper()
    role = str(agent_role).lower()
    if "TRANSFER" in act or role == "transfer":
        return "🚚", "Move Stock Between Stores"
    if "MARKDOWN" in act or "PROMO" in act or role == "markdown":
        return "🏷️", "Clearance Price Discount"
    if "REPLENISHMENT" in act or "ORDER" in act or role == "replenishment":
        if "HOLD" in act:
            return "⏸️", "Pause Next Delivery"
        if "REDUCE" in act:
            return "📉", "Reduce Next Order"
        if "EXPEDITE" in act:
            return "⚡", "Top-Up Restock Order"
        return "📦", "Restock Order"
    if "RESCUE" in act or "EXPIRY" in act or "ROTATION" in act or role == "freshness":
        if "RESCUE" in act:
            return "🤝", "Quick Sale or Food Donation"
        return "🥬", "Sell Earliest Batch First"
    return "📈", "Customer Demand Watch"


def friendly_recommendation_details(row: Any, params: dict[str, Any]) -> tuple[str, str, str]:
    """Extract plain-English (problem_text, action_text, quantity_label) for a recommendation card."""
    role = str(row["agent_role"]).lower()
    act = str(row["action_type"]).upper()
    prod = str(row["product_name"])
    store = str(row["store_name"])

    if role == "transfer":
        qty = float(params.get("transfer_qty", row["expected_waste_reduction_units"] or 0))
        src = str(params.get("source_store_name", store))
        dst = str(params.get("target_store_name", "nearby Mysuru store"))
        dte = int(params.get("days_to_expiry_now", 2))
        problem = f"{src} has extra {prod} ({dte} days left), while {dst} is running low."
        action = f"Send {qty:.0f} units of {prod} from {src} to {dst}."
        qty_str = f"{qty:.0f} units"
        return problem, action, qty_str

    if role == "markdown":
        elig = float(params.get("eligible_units", 0))
        disc = float(params.get("recommended_discount_pct", 0.2)) * 100
        cur_p = float(params.get("current_price", 0))
        new_p = float(params.get("discounted_price", 0))
        dte = int(params.get("days_to_expiry", 1))
        day_txt = "tomorrow" if dte <= 1 else f"in {dte} days"
        problem = f"{elig:.0f} units of {prod} at {store} expire {day_txt} and may not sell at full price."
        action = f"Offer a {disc:.0f}% discount ({format_inr(cur_p)} → {format_inr(new_p)}) today to clear stock."
        qty_str = f"{elig:.0f} units"
        return problem, action, qty_str

    if role == "replenishment":
        rec_q = float(params.get("recommended_order_qty", 0))
        base_q = float(params.get("baseline_policy_order_qty", 0))
        cur_s = float(params.get("current_active_stock", 0))
        if "HOLD" in act or rec_q == 0:
            problem = f"{store} already has {cur_s:.0f} units of {prod} on hand with spoilage risk."
            action = f"Pause the next {prod} order today so current stock sells through first."
            qty_str = f"{base_q:.0f} units held"
        elif "REDUCE" in act:
            cut = max(0.0, base_q - rec_q)
            problem = f"Incoming or existing {prod} stock at {store} covers part of upcoming demand."
            action = f"Order {rec_q:.0f} units instead of {base_q:.0f} units (reduce by {cut:.0f} units)."
            qty_str = f"{rec_q:.0f} units order"
        else:
            problem = f"{store} has {cur_s:.0f} units of {prod} and needs fresh stock to avoid empty shelves."
            action = f"Order {rec_q:.0f} fresh units of {prod} for tomorrow's delivery."
            qty_str = f"{rec_q:.0f} units order"
        return problem, action, qty_str

    if role == "freshness":
        qty = float(params.get("quantity_on_hand", 0))
        unsold = float(params.get("projected_unsold_units", 0))
        dte = int(params.get("days_to_expiry", 1))
        channel = str(params.get("recommended_channel", "standard_fefo"))
        day_txt = "tomorrow" if dte <= 1 else f"in {dte} days"
        problem = f"{qty:.0f} units of {prod} at {store} expire {day_txt} ({unsold:.0f} units at risk of waste)."
        if channel == "donation_rescue":
            action = "Move to front counter for quick sale today; donate unsold packs to local food bank by evening."
        elif channel == "markdown_candidate":
            action = "Place at front of display and prepare a clearance discount."
        elif channel == "transfer_candidate":
            action = "Keep chilled and prioritize moving surplus units to a busier store."
        else:
            action = "Place older packs at the front of the shelf so customers pick them first."
        return problem, action, f"{qty:.0f} units"

    # Demand watch
    p50 = float(params.get("p50_7d_total", 0))
    ratio = float(params.get("forecast_vs_recent_ratio", 1.0))
    pct = (ratio - 1.0) * 100
    if ratio >= 1.10:
        problem = f"Customer demand for {prod} at {store} is trending {pct:+.0f}% higher than recent weeks."
        action = f"Plan shelf space and restocking for ~{p50:.0f} units over the next 7 days."
    elif ratio <= 0.90:
        problem = f"Customer demand for {prod} at {store} is {abs(pct):.0f}% slower than recent weeks."
        action = f"Order conservatively (~{p50:.0f} units over 7 days) to avoid overstocking."
    else:
        problem = f"Daily sales of {prod} at {store} are fluctuating more than usual."
        action = f"Check {prod} shelf stock daily (expected ~{p50:.0f} units over 7 days)."
    return problem, action, f"~{p50:.0f} units (7d)"
