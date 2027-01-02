"""Production SaaS design system with full Light Mode (default) and Dark Mode support."""

from __future__ import annotations

import html
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit as st

_LOGO_SVG_PATH = Path(__file__).resolve().parent / "assets" / "logo.svg"


@lru_cache(maxsize=1)
def get_brand_logo_svg() -> str:
    """Load the project's custom inline SVG brand mark with safe fallback."""
    if _LOGO_SVG_PATH.exists():
        return _LOGO_SVG_PATH.read_text(encoding="utf-8").strip()
    return "🥬"


def get_brand_logo_html(size: int = 34) -> str:
    """Return a sized inline SVG emblem for headings, cards, and navigation."""
    svg = get_brand_logo_svg()
    if not svg.startswith("<svg"):
        return html.escape(svg)
    return svg.replace(
        'width="64" height="64"',
        f'width="{int(size)}" height="{int(size)}" aria-hidden="true"',
        1,
    )

THEME_STATE_KEY = "ui_theme_mode"
DEFAULT_THEME_MODE = "light"
VALID_THEME_MODES = ("light", "dark")


@dataclass(frozen=True)
class ThemePalette:
    """Complete semantic color, border, shadow, and chart token set for a UI theme."""

    mode: str  # 'light' | 'dark'
    bg_main: str
    bg_sidebar: str
    bg_card: str
    bg_subtle: str
    bg_elevated: str
    border_card: str
    border_strong: str
    text_primary: str
    text_secondary: str
    text_muted: str
    primary_green: str
    accent_green_text: str
    accent_green_soft: str
    button_primary_bg: str
    button_primary_hover: str
    button_primary_text: str
    color_warning: str
    color_critical: str
    color_info: str
    badge_red_bg: str
    badge_red_fg: str
    badge_red_border: str
    badge_amber_bg: str
    badge_amber_fg: str
    badge_amber_border: str
    badge_green_bg: str
    badge_green_fg: str
    badge_green_border: str
    badge_blue_bg: str
    badge_blue_fg: str
    badge_blue_border: str
    badge_teal_bg: str
    badge_teal_fg: str
    badge_teal_border: str
    badge_purple_bg: str
    badge_purple_fg: str
    badge_purple_border: str
    badge_slate_bg: str
    badge_slate_fg: str
    badge_slate_border: str
    shadow_card: str
    shadow_hover: str
    plotly_template: str
    chart_grid_x: str
    chart_grid_y: str
    chart_tooltip_bg: str
    chart_tooltip_border: str
    chart_tooltip_fg: str
    cone_fill: str
    category_palette: tuple[str, ...]


LIGHT_PALETTE = ThemePalette(
    mode="light",
    bg_main="#EFF7F2",
    bg_sidebar="#F5FBF7",
    bg_card="#FFFFFF",
    bg_subtle="#E2F2E8",
    bg_elevated="#ECF7F0",
    border_card="#CBE5D4",
    border_strong="#96CCA8",
    text_primary="#0F2417",
    text_secondary="#355943",
    text_muted="#597D67",
    primary_green="#16A34A",
    accent_green_text="#15803D",
    accent_green_soft="rgba(22, 163, 74, 0.13)",
    button_primary_bg="#16A34A",
    button_primary_hover="#15803D",
    button_primary_text="#FFFFFF",
    color_warning="#D97706",
    color_critical="#DC2626",
    color_info="#0D9488",
    badge_red_bg="rgba(220, 38, 38, 0.09)",
    badge_red_fg="#B91C1C",
    badge_red_border="rgba(220, 38, 38, 0.28)",
    badge_amber_bg="rgba(217, 119, 6, 0.11)",
    badge_amber_fg="#B45309",
    badge_amber_border="rgba(217, 119, 6, 0.30)",
    badge_green_bg="rgba(22, 163, 74, 0.12)",
    badge_green_fg="#15803D",
    badge_green_border="rgba(22, 163, 74, 0.32)",
    badge_blue_bg="rgba(37, 99, 235, 0.09)",
    badge_blue_fg="#1D4ED8",
    badge_blue_border="rgba(37, 99, 235, 0.25)",
    badge_teal_bg="rgba(13, 148, 136, 0.11)",
    badge_teal_fg="#0F766E",
    badge_teal_border="rgba(13, 148, 136, 0.30)",
    badge_purple_bg="rgba(124, 58, 237, 0.10)",
    badge_purple_fg="#6D28D9",
    badge_purple_border="rgba(124, 58, 237, 0.28)",
    badge_slate_bg="#E7F4EC",
    badge_slate_fg="#234832",
    badge_slate_border="#BCE0C9",
    shadow_card="0 1px 3px rgba(15, 68, 36, 0.07), 0 1px 2px rgba(22, 163, 74, 0.05)",
    shadow_hover="0 8px 20px rgba(21, 128, 61, 0.12)",
    plotly_template="plotly_white",
    chart_grid_x="rgba(150, 204, 168, 0.35)",
    chart_grid_y="rgba(150, 204, 168, 0.58)",
    chart_tooltip_bg="#0F2417",
    chart_tooltip_border="#16A34A",
    chart_tooltip_fg="#F0FDF4",
    cone_fill="rgba(22, 163, 74, 0.18)",
    category_palette=("#16A34A", "#059669", "#2563EB", "#D97706", "#0D9488"),
)

DARK_PALETTE = ThemePalette(
    mode="dark",
    bg_main="#0B1611",
    bg_sidebar="#101F18",
    bg_card="#15271F",
    bg_subtle="#1C3429",
    bg_elevated="#1F382C",
    border_card="#274938",
    border_strong="#376950",
    text_primary="#F0FAF4",
    text_secondary="#B4D3C0",
    text_muted="#82A892",
    primary_green="#22C55E",
    accent_green_text="#4ADE80",
    accent_green_soft="rgba(34, 197, 94, 0.20)",
    button_primary_bg="#22C55E",
    button_primary_hover="#16A34A",
    button_primary_text="#04210F",
    color_warning="#F4B942",
    color_critical="#E05252",
    color_info="#2DD4BF",
    badge_red_bg="rgba(224, 82, 82, 0.18)",
    badge_red_fg="#FF8A8A",
    badge_red_border="rgba(224, 82, 82, 0.50)",
    badge_amber_bg="rgba(244, 185, 66, 0.18)",
    badge_amber_fg="#FFD166",
    badge_amber_border="rgba(244, 185, 66, 0.50)",
    badge_green_bg="rgba(34, 197, 94, 0.20)",
    badge_green_fg="#4ADE80",
    badge_green_border="rgba(34, 197, 94, 0.50)",
    badge_blue_bg="rgba(92, 156, 230, 0.18)",
    badge_blue_fg="#93C5FD",
    badge_blue_border="rgba(92, 156, 230, 0.45)",
    badge_teal_bg="rgba(45, 212, 191, 0.18)",
    badge_teal_fg="#5EEAD4",
    badge_teal_border="rgba(45, 212, 191, 0.45)",
    badge_purple_bg="rgba(167, 139, 250, 0.18)",
    badge_purple_fg="#C4B5FD",
    badge_purple_border="rgba(167, 139, 250, 0.45)",
    badge_slate_bg="#172A21",
    badge_slate_fg="#CAE5D5",
    badge_slate_border="#2B4E3C",
    shadow_card="0 2px 8px rgba(0, 0, 0, 0.30)",
    shadow_hover="0 8px 20px rgba(16, 185, 129, 0.16)",
    plotly_template="plotly_dark",
    chart_grid_x="rgba(43, 73, 56, 0.55)",
    chart_grid_y="rgba(55, 105, 80, 0.65)",
    chart_tooltip_bg="#0E1C15",
    chart_tooltip_border="#22C55E",
    chart_tooltip_fg="#F0FAF4",
    cone_fill="rgba(34, 197, 94, 0.24)",
    category_palette=("#22C55E", "#10B981", "#5C9CE6", "#F4B942", "#2DD4BF"),
)

# Backward-compatible dark-palette constants preserved for external imports
BG_MAIN = DARK_PALETTE.bg_main
BG_SIDEBAR = DARK_PALETTE.bg_sidebar
BG_CARD = DARK_PALETTE.bg_card
BORDER_CARD = DARK_PALETTE.border_card
TEXT_PRIMARY = DARK_PALETTE.text_primary
TEXT_SECONDARY = DARK_PALETTE.text_secondary
COLOR_GREEN = DARK_PALETTE.primary_green
COLOR_WARNING = DARK_PALETTE.color_warning
COLOR_CRITICAL = DARK_PALETTE.color_critical
COLOR_INFO = DARK_PALETTE.color_info


def get_active_theme() -> str:
    """Return the current session theme (`'light'` by default, or `'dark'`), persisting in session_state."""
    try:
        raw = str(st.session_state.get(THEME_STATE_KEY, DEFAULT_THEME_MODE) or "").strip().lower()
        mode = raw if raw in VALID_THEME_MODES else DEFAULT_THEME_MODE
        if st.session_state.get(THEME_STATE_KEY) != mode:
            st.session_state[THEME_STATE_KEY] = mode
        return mode
    except Exception:
        return DEFAULT_THEME_MODE


def set_active_theme(mode: str) -> str:
    """Persist `'light'` or `'dark'` in Streamlit session_state without altering auth or data state."""
    cleaned = str(mode or "").strip().lower()
    resolved = cleaned if cleaned in VALID_THEME_MODES else DEFAULT_THEME_MODE
    st.session_state[THEME_STATE_KEY] = resolved
    return resolved


def get_theme_palette(theme_mode: str | None = None) -> ThemePalette:
    """Resolve the active `ThemePalette` (`LIGHT_PALETTE` by default, or `DARK_PALETTE`)."""
    resolved = (
        str(theme_mode).strip().lower()
        if theme_mode is not None
        else get_active_theme()
    )
    return DARK_PALETTE if resolved == "dark" else LIGHT_PALETTE


def render_theme_switcher(location: str = "sidebar") -> str:
    """Render a persistent Light/Dark mode toggle that updates session theme without resetting user state."""
    current_mode = get_active_theme()
    is_dark = current_mode == "dark"
    widget_key = f"theme_toggle_{location}"
    st.session_state[widget_key] = is_dark

    def _on_toggle_change() -> None:
        toggled_dark = bool(st.session_state.get(widget_key, False))
        set_active_theme("dark" if toggled_dark else "light")

    label = "🌙 Dark Mode" if is_dark else "☀️ Light Mode"
    st.toggle(
        label,
        key=widget_key,
        on_change=_on_toggle_change,
        help="Switch between Light Mode and Dark Mode. Your preference is saved across all pages.",
    )
    return get_active_theme()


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


def inject_saas_styles(theme_mode: str | None = None) -> ThemePalette:
    """Inject cohesive Light/Dark SaaS CSS variables and component styles across all 7 pages."""
    p = get_theme_palette(theme_mode)
    color_scheme = "dark" if p.mode == "dark" else "light"
    table_header_bg = "#ECF7F0" if p.mode == "light" else "#101F18"
    table_row_hover = "rgba(22, 163, 74, 0.08)" if p.mode == "light" else "rgba(34, 197, 94, 0.10)"
    scrollbar_thumb = "#96CCA8" if p.mode == "light" else "#2F5944"

    st.markdown(
        f"""
        <style>
        /* ===================================================================
           Zero-Waste Grocery Design Tokens ({p.mode.upper()} MODE)
           =================================================================== */
        :root,
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"] {{
            color-scheme: {color_scheme} !important;
            --zw-bg-main: {p.bg_main};
            --zw-bg-sidebar: {p.bg_sidebar};
            --zw-bg-card: {p.bg_card};
            --zw-bg-subtle: {p.bg_subtle};
            --zw-bg-elevated: {p.bg_elevated};
            --zw-border: {p.border_card};
            --zw-border-strong: {p.border_strong};
            --zw-text-primary: {p.text_primary};
            --zw-text-secondary: {p.text_secondary};
            --zw-text-muted: {p.text_muted};
            --zw-green: {p.primary_green};
            --zw-green-text: {p.accent_green_text};
            --zw-green-soft: {p.accent_green_soft};
            --zw-btn-primary-bg: {p.button_primary_bg};
            --zw-btn-primary-hover: {p.button_primary_hover};
            --zw-btn-primary-fg: {p.button_primary_text};
            --zw-warning: {p.color_warning};
            --zw-critical: {p.color_critical};
            --zw-info: {p.color_info};
            --zw-radius-card: 12px;
            --zw-shadow-card: {p.shadow_card};
            --zw-shadow-hover: {p.shadow_hover};

            /* Override Streamlit runtime CSS variables for native widgets & popovers */
            --primary-color: {p.primary_green};
            --background-color: {p.bg_main};
            --secondary-background-color: {p.bg_subtle};
            --text-color: {p.text_primary};
        }}

        /* Page & Header Surfaces — Eco-fresh emerald ambiance with clean top alignment */
        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            background-color: var(--zw-bg-main) !important;
            background-image:
                radial-gradient(circle at 10% 0%, var(--zw-green-soft) 0%, transparent 40%),
                radial-gradient(circle at 92% 6%, var(--zw-green-soft) 0%, transparent 34%) !important;
            color: var(--zw-text-primary) !important;
            overflow-x: hidden !important;
        }}
        header[data-testid="stHeader"] {{
            height: 2.25rem !important;
            min-height: 2.25rem !important;
            background-color: transparent !important;
            border-bottom: none !important;
            pointer-events: none;
        }}
        header[data-testid="stHeader"] * {{
            pointer-events: auto;
        }}
        .block-container {{
            padding-top: 2.35rem !important;
            padding-bottom: 2.25rem !important;
            padding-left: clamp(1rem, 2.5vw, 2.25rem);
            padding-right: clamp(1rem, 2.5vw, 2.25rem);
            max-width: 1280px;
        }}

        /* Typography Hierarchy */
        h1, h2, h3, h4, h5, h6, .stSubheader {{
            color: var(--zw-text-primary) !important;
            letter-spacing: -0.015em;
            font-weight: 700 !important;
        }}
        p, li, label, [data-testid="stMarkdownContainer"] {{
            color: var(--zw-text-primary);
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            color: var(--zw-text-secondary) !important;
            font-size: 0.9rem !important;
            line-height: 1.45 !important;
        }}
        hr {{
            border-color: var(--zw-border) !important;
            opacity: 1 !important;
        }}

        /* Sidebar Navigation & Optimized Width (More Canvas Space on Laptops) */
        section[data-testid="stSidebar"] {{
            background-color: var(--zw-bg-sidebar) !important;
            border-right: 1px solid var(--zw-border) !important;
            border-top: 3px solid var(--zw-green) !important;
        }}
        @media (min-width: 992px) {{
            section[data-testid="stSidebar"][aria-expanded="true"] {{
                width: clamp(244px, 18.2vw, 268px) !important;
                min-width: clamp(244px, 18.2vw, 268px) !important;
                max-width: 268px !important;
            }}
        }}
        section[data-testid="stSidebar"] > div {{
            background-color: var(--zw-bg-sidebar) !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
            padding-top: 1rem !important;
            padding-left: 0.95rem !important;
            padding-right: 0.95rem !important;
            padding-bottom: 1.25rem !important;
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {{
            color: var(--zw-text-primary) !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: var(--zw-text-secondary) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 4px !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
            background-color: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 10px !important;
            padding: 8px 11px !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: background-color 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease, transform 0.16s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{
            background-color: var(--zw-bg-subtle) !important;
            border-color: var(--zw-border) !important;
            transform: translateX(2px) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:active {{
            transform: scale(0.97) translateX(1px) !important;
            box-shadow: 0 0 0 3px var(--zw-green-soft) !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
            background-color: var(--zw-green-soft) !important;
            border: 1px solid var(--zw-green) !important;
            border-left: 3.5px solid var(--zw-green) !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
            font-weight: 700 !important;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {{
            color: var(--zw-green-text) !important;
            font-weight: 700 !important;
        }}

        /* KPI Metric Cards — Balanced Retail SaaS Alignment, Pill Deltas & Subtle Accent */
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
            display: flex;
            flex-direction: column;
            min-width: 0;
        }}
        div[data-testid="stMetric"] {{
            background-color: var(--zw-bg-card) !important;
            border: 1px solid var(--zw-border) !important;
            border-radius: var(--zw-radius-card) !important;
            padding: 16px 18px 14px 18px !important;
            min-height: 126px;
            height: 100%;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 6px;
            box-sizing: border-box;
            box-shadow: var(--zw-shadow-card) !important;
            animation: zw-fade-up 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: box-shadow 0.2s ease, border-color 0.2s ease, transform 0.2s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        div[data-testid="stMetric"]:hover {{
            box-shadow: var(--zw-shadow-hover) !important;
            border-color: var(--zw-border-strong) !important;
            transform: translateY(-2px);
        }}
        /* Subtle sustainability highlight on the primary savings KPI card (4th column) */
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(4) div[data-testid="stMetric"] {{
            border-top: 3px solid var(--zw-green) !important;
        }}
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] p {{
            color: var(--zw-text-secondary) !important;
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em !important;
            line-height: 1.35 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            word-break: break-word !important;
            margin: 0 !important;
        }}
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {{
            color: var(--zw-text-primary) !important;
            font-size: clamp(1.32rem, 1.85vw, 1.72rem) !important;
            font-weight: 800 !important;
            font-variant-numeric: tabular-nums !important;
            letter-spacing: -0.02em !important;
            line-height: 1.2 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            word-break: break-word !important;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(4) div[data-testid="stMetricValue"],
        div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:nth-child(4) div[data-testid="stMetricValue"] > div {{
            color: var(--zw-green-text) !important;
        }}
        div[data-testid="stMetricDelta"] {{
            margin-top: 2px !important;
        }}
        div[data-testid="stMetricDelta"] > div {{
            display: inline-flex !important;
            align-items: center !important;
            gap: 4px !important;
            width: fit-content !important;
            max-width: 100% !important;
            padding: 3px 9px !important;
            border-radius: 999px !important;
            background-color: var(--zw-bg-elevated) !important;
            border: 1px solid var(--zw-border) !important;
            font-size: 0.76rem !important;
            font-weight: 600 !important;
            font-variant-numeric: tabular-nums !important;
            line-height: 1.3 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }}
        div[data-testid="stMetricDelta"] svg {{
            width: 0.75rem !important;
            height: 0.75rem !important;
            flex-shrink: 0 !important;
        }}

        /* Inputs, Dropdowns, Popover Menus, Tabs, Toggle Switches & Sliders */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] {{
            background-color: var(--zw-bg-card) !important;
            border-color: var(--zw-border-strong) !important;
            color: var(--zw-text-primary) !important;
            border-radius: 10px !important;
            transition: border-color 0.14s ease, box-shadow 0.14s ease !important;
        }}
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within,
        div[data-baseweb="base-input"]:focus-within {{
            border-color: var(--zw-green) !important;
            box-shadow: 0 0 0 2px var(--zw-green-soft) !important;
        }}
        div[data-testid="stCheckbox"] {{
            overflow: visible !important;
            padding-top: 2px !important;
            padding-bottom: 2px !important;
        }}
        div[data-testid="stCheckbox"] label[data-baseweb="checkbox"] {{
            align-items: center !important;
            gap: 8px !important;
            overflow: visible !important;
        }}
        div[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:has(input:checked) > div:first-child {{
            background-color: var(--zw-green) !important;
            border-color: var(--zw-green) !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="input"] input {{
            color: var(--zw-text-primary) !important;
        }}
        div[data-baseweb="input"] input::placeholder {{
            color: var(--zw-text-muted) !important;
            opacity: 1 !important;
        }}
        div[data-baseweb="popover"] > div,
        ul[data-baseweb="menu"],
        div[role="listbox"] {{
            background-color: var(--zw-bg-card) !important;
            border: 1px solid var(--zw-border-strong) !important;
            border-radius: 10px !important;
            box-shadow: var(--zw-shadow-hover) !important;
        }}
        ul[data-baseweb="menu"] li,
        div[role="option"] {{
            color: var(--zw-text-primary) !important;
            background-color: var(--zw-bg-card) !important;
        }}
        ul[data-baseweb="menu"] li:hover,
        div[role="option"]:hover,
        div[role="option"][aria-selected="true"] {{
            background-color: var(--zw-bg-subtle) !important;
        }}

        /* Tabs — Visually Distinct Segmented Pill Bar with Green Active Accent */
        div[data-baseweb="tab-list"] {{
            background-color: var(--zw-bg-elevated) !important;
            border: 1px solid var(--zw-border) !important;
            border-radius: 11px !important;
            padding: 4px !important;
            gap: 6px !important;
            margin-bottom: 0.35rem !important;
        }}
        button[data-baseweb="tab"] {{
            flex: 1 1 auto;
            justify-content: center !important;
            color: var(--zw-text-secondary) !important;
            font-weight: 600 !important;
            font-size: 0.92rem !important;
            background-color: transparent !important;
            border-radius: 8px !important;
            padding: 7px 14px !important;
            transition: background-color 0.14s ease, color 0.14s ease, transform 0.12s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.14s ease !important;
        }}
        button[data-baseweb="tab"]:hover {{
            color: var(--zw-text-primary) !important;
            background-color: var(--zw-bg-subtle) !important;
        }}
        button[data-baseweb="tab"]:active {{
            transform: scale(0.97) !important;
            box-shadow: 0 0 0 3px var(--zw-green-soft) !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--zw-green-text) !important;
            background-color: var(--zw-bg-card) !important;
            font-weight: 700 !important;
            box-shadow: var(--zw-shadow-card) !important;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: var(--zw-green) !important;
            height: 2px !important;
        }}

        /* Primary & Secondary Action Buttons — Uniform Height, Alignment & Smooth Click Ripple Animation */
        @keyframes zw-click-pulse {{
            0% {{
                box-shadow: 0 0 0 0 var(--zw-green-soft);
            }}
            70% {{
                box-shadow: 0 0 0 9px rgba(22, 163, 74, 0);
            }}
            100% {{
                box-shadow: 0 0 0 0 rgba(22, 163, 74, 0);
            }}
        }}
        @keyframes zw-fade-up {{
            from {{
                opacity: 0;
                transform: translateY(6px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {{
            position: relative !important;
            overflow: hidden !important;
            cursor: pointer !important;
            min-height: 2.55rem !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background-color: var(--zw-btn-primary-bg) !important;
            border: 1px solid var(--zw-btn-primary-bg) !important;
            color: var(--zw-btn-primary-fg) !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.08) !important;
            transition: background-color 0.16s ease, transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease !important;
        }}
        button[kind="primary"]::after,
        button[data-testid="stBaseButton-primary"]::after,
        button[kind="secondary"]::after,
        button[data-testid="stBaseButton-secondary"]::after {{
            content: "" !important;
            position: absolute !important;
            inset: 0 !important;
            background: radial-gradient(circle, rgba(255, 255, 255, 0.32) 10%, transparent 65%) !important;
            transform: scale(0) !important;
            opacity: 0 !important;
            pointer-events: none !important;
            transition: transform 0.38s cubic-bezier(0.22, 1, 0.36, 1), opacity 0.38s ease !important;
        }}
        button[kind="secondary"]::after,
        button[data-testid="stBaseButton-secondary"]::after {{
            background: radial-gradient(circle, var(--zw-green-soft) 15%, transparent 68%) !important;
        }}
        button[kind="primary"]:active::after,
        button[data-testid="stBaseButton-primary"]:active::after,
        button[kind="secondary"]:active::after,
        button[data-testid="stBaseButton-secondary"]:active::after {{
            transform: scale(2.4) !important;
            opacity: 1 !important;
            transition: 0s !important;
        }}
        button[kind="primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover {{
            background-color: var(--zw-btn-primary-hover) !important;
            border-color: var(--zw-btn-primary-hover) !important;
            transform: translateY(-1.5px) !important;
            box-shadow: 0 6px 16px var(--zw-green-soft) !important;
        }}
        button[kind="primary"]:active,
        button[data-testid="stBaseButton-primary"]:active {{
            transform: scale(0.96) translateY(0) !important;
            box-shadow: 0 0 0 4px var(--zw-green-soft) !important;
            animation: zw-click-pulse 0.4s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        button[kind="primary"]:focus-visible,
        button[data-testid="stBaseButton-primary"]:focus-visible,
        button[kind="secondary"]:focus-visible,
        button[data-testid="stBaseButton-secondary"]:focus-visible,
        button[data-baseweb="tab"]:focus-visible {{
            outline: none !important;
            box-shadow: 0 0 0 3px var(--zw-green-soft) !important;
        }}
        button[kind="primary"] p,
        button[kind="primary"] span,
        button[data-testid="stBaseButton-primary"] p,
        button[data-testid="stBaseButton-primary"] span {{
            color: var(--zw-btn-primary-fg) !important;
            font-weight: 700 !important;
        }}
        button[kind="secondary"],
        button[data-testid="stBaseButton-secondary"] {{
            position: relative !important;
            overflow: hidden !important;
            cursor: pointer !important;
            min-height: 2.55rem !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background-color: var(--zw-bg-card) !important;
            border: 1px solid var(--zw-border-strong) !important;
            color: var(--zw-text-primary) !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            transition: background-color 0.16s ease, border-color 0.16s ease, transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease !important;
        }}
        button[kind="secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover {{
            background-color: var(--zw-bg-subtle) !important;
            border-color: var(--zw-green) !important;
            transform: translateY(-1.5px) !important;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08) !important;
        }}
        button[kind="secondary"]:active,
        button[data-testid="stBaseButton-secondary"]:active {{
            transform: scale(0.96) translateY(0) !important;
            border-color: var(--zw-green) !important;
            box-shadow: 0 0 0 4px var(--zw-green-soft) !important;
            animation: zw-click-pulse 0.4s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        div[data-testid="stCheckbox"] label[data-baseweb="checkbox"] {{
            cursor: pointer !important;
            transition: transform 0.14s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        div[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:active {{
            transform: scale(0.97) !important;
        }}
        @media (prefers-reduced-motion: reduce) {{
            button[kind="primary"],
            button[data-testid="stBaseButton-primary"],
            button[kind="secondary"],
            button[data-testid="stBaseButton-secondary"],
            button[data-baseweb="tab"],
            section[data-testid="stSidebar"] div[role="radiogroup"] > label,
            div[data-testid="stCheckbox"] label[data-baseweb="checkbox"],
            details[data-testid="stExpander"] summary,
            .zw-card,
            .zw-tier-card,
            .zw-agent-tile,
            div[data-testid="stMetric"] {{
                transition: none !important;
                animation: none !important;
            }}
            button[kind="primary"]:hover,
            button[kind="primary"]:active,
            button[kind="secondary"]:hover,
            button[kind="secondary"]:active,
            button[data-baseweb="tab"]:active,
            section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover,
            section[data-testid="stSidebar"] div[role="radiogroup"] > label:active,
            div[data-testid="stCheckbox"] label[data-baseweb="checkbox"]:active,
            details[data-testid="stExpander"] summary:active,
            .zw-card:hover,
            div[data-testid="stMetric"]:hover {{
                transform: none !important;
            }}
        }}
        button[kind="secondary"] p,
        button[kind="secondary"] span,
        button[data-testid="stBaseButton-secondary"] p,
        button[data-testid="stBaseButton-secondary"] span {{
            color: var(--zw-text-primary) !important;
        }}

        /* Expanders & Native Alerts */
        details[data-testid="stExpander"] {{
            background-color: var(--zw-bg-card) !important;
            border: 1px solid var(--zw-border) !important;
            border-radius: 12px !important;
            box-shadow: var(--zw-shadow-card) !important;
            transition: border-color 0.16s ease, box-shadow 0.18s ease !important;
        }}
        details[data-testid="stExpander"] summary {{
            background-color: var(--zw-bg-elevated) !important;
            border-radius: 12px !important;
            cursor: pointer !important;
            transition: background-color 0.15s ease, transform 0.14s cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}
        details[data-testid="stExpander"] summary:hover {{
            background-color: var(--zw-bg-subtle) !important;
        }}
        details[data-testid="stExpander"] summary:active {{
            transform: scale(0.992) !important;
        }}
        details[data-testid="stExpander"] summary p,
        details[data-testid="stExpander"] summary span {{
            color: var(--zw-text-primary) !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stAlert"] {{
            border-radius: 12px !important;
            border: 1px solid var(--zw-border) !important;
        }}

        /* Plotly Chart & Glide DataFrame Containers (Theme-Synchronized Canvas) */
        div[data-testid="stPlotlyChart"] {{
            background-color: var(--zw-bg-card) !important;
            border: 1px solid var(--zw-border) !important;
            border-radius: var(--zw-radius-card) !important;
            padding: 8px 10px !important;
            margin-top: 0.35rem !important;
            margin-bottom: 0.75rem !important;
            box-shadow: var(--zw-shadow-card) !important;
            overflow: hidden !important;
        }}
        div[data-testid="stDataFrame"] {{
            --gdg-bg-cell: {p.bg_card};
            --gdg-bg-cell-medium: {p.bg_elevated};
            --gdg-bg-header: {table_header_bg};
            --gdg-bg-header-has-focus: {p.bg_subtle};
            --gdg-bg-header-hovered: {p.bg_subtle};
            --gdg-bg-bubble: {p.bg_subtle};
            --gdg-bg-bubble-selected: {p.primary_green};
            --gdg-bg-search-result: {p.accent_green_soft};
            --gdg-text-dark: {p.text_primary};
            --gdg-text-medium: {p.text_secondary};
            --gdg-text-light: {p.text_muted};
            --gdg-text-bubble: {p.text_primary};
            --gdg-text-header: {p.text_primary};
            --gdg-text-header-selected: {p.button_primary_text};
            --gdg-border-color: {p.border_card};
            --gdg-horizontal-border-color: {p.border_card};
            --gdg-accent-color: {p.primary_green};
            --gdg-accent-light: {p.accent_green_soft};
            background-color: var(--zw-bg-card) !important;
            border: 1px solid var(--zw-border) !important;
            border-radius: 12px !important;
            box-shadow: var(--zw-shadow-card) !important;
            overflow: hidden !important;
        }}
        table {{
            background-color: var(--zw-bg-card) !important;
            color: var(--zw-text-primary) !important;
            border-color: var(--zw-border) !important;
        }}
        thead tr th {{
            background-color: {table_header_bg} !important;
            color: var(--zw-text-primary) !important;
        }}
        tbody tr:hover {{
            background-color: {table_row_hover} !important;
        }}

        /* Custom Scrollbar Polish */
        ::-webkit-scrollbar {{
            width: 8px;
            height: 8px;
        }}
        ::-webkit-scrollbar-thumb {{
            background: {scrollbar_thumb};
            border-radius: 999px;
        }}

        /* ===================================================================
           Reusable SaaS Card & Badge Components (Theme-Adaptive)
           =================================================================== */
        .zw-auth-topbar-pill {{
            display: flex;
            align-items: center;
            padding: 2px 0;
        }}
        div[data-testid="column"]:has(#zw-login-toggle-anchor) div[data-testid="stCheckbox"] {{
            display: flex !important;
            justify-content: flex-end !important;
        }}
        .zw-brand-inline {{
            display: inline-flex;
            align-items: center;
            gap: 11px;
        }}
        .zw-brand-logo-wrap {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 10px;
            box-shadow: 0 3px 10px var(--zw-green-soft);
            flex-shrink: 0;
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s ease;
        }}
        .zw-brand-logo-wrap:hover {{
            transform: scale(1.05) rotate(-2deg);
            box-shadow: 0 6px 16px var(--zw-green-soft);
        }}
        .zw-auth-hero {{
            background: linear-gradient(135deg, var(--zw-bg-card) 0%, var(--zw-bg-elevated) 55%, var(--zw-green-soft) 100%);
            border: 1px solid var(--zw-border);
            border-top: 4px solid var(--zw-green);
            border-radius: 14px;
            padding: 15px 20px 14px 20px;
            margin-top: 0.15rem;
            margin-bottom: 0.45rem;
            box-shadow: var(--zw-shadow-card);
            animation: zw-fade-up 0.28s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .zw-auth-hero-title {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.32rem;
            font-weight: 800;
            color: var(--zw-text-primary);
            margin-bottom: 5px;
            letter-spacing: -0.02em;
            line-height: 1.25;
        }}
        .zw-auth-hero-sub {{
            font-size: 0.88rem;
            color: var(--zw-text-secondary);
            line-height: 1.44;
        }}
        .zw-auth-demo-box {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 11px;
            padding: 10px 15px 9px 15px;
            margin-bottom: 0.3rem;
        }}
        .zw-auth-btn-hint {{
            font-size: 0.78rem;
            color: var(--zw-text-muted);
            text-align: center;
            margin-top: -4px;
            margin-bottom: 2px;
            line-height: 1.3;
        }}
        .zw-auth-divider {{
            display: flex;
            align-items: center;
            gap: 10px;
            margin: 6px 0 8px 0;
            color: var(--zw-text-muted);
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .zw-auth-divider::before,
        .zw-auth-divider::after {{
            content: "";
            flex: 1;
            border-bottom: 1px solid var(--zw-border);
        }}
        .zw-sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 9px;
            margin-bottom: 10px;
            padding-bottom: 10px;
            border-bottom: 1px solid var(--zw-border);
        }}
        .zw-sidebar-brand-icon {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 3px 10px var(--zw-green-soft);
            transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        .zw-sidebar-brand:hover .zw-sidebar-brand-icon {{
            transform: scale(1.06) rotate(-2deg);
        }}
        .zw-sidebar-brand-title {{
            font-size: 0.98rem;
            font-weight: 800;
            color: var(--zw-text-primary);
            line-height: 1.2;
            letter-spacing: -0.015em;
        }}
        .zw-sidebar-brand-sub {{
            font-size: 0.75rem;
            color: var(--zw-text-muted);
            margin-top: 1px;
        }}
        .zw-sidebar-profile {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-left: 3px solid var(--zw-green);
            border-radius: 10px;
            padding: 9px 12px;
            margin-top: 4px;
            margin-bottom: 8px;
            box-shadow: var(--zw-shadow-card);
        }}
        .zw-sidebar-profile-name {{
            font-size: 0.86rem;
            font-weight: 700;
            color: var(--zw-text-primary);
            line-height: 1.3;
        }}
        .zw-sidebar-profile-role {{
            font-size: 0.76rem;
            color: var(--zw-text-secondary);
            margin-top: 2px;
        }}
        .zw-sidebar-meta {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 10px;
            padding: 9px 11px;
            font-size: 0.8rem;
            color: var(--zw-text-secondary);
            line-height: 1.55;
        }}
        .zw-welcome-banner {{
            background: linear-gradient(135deg, var(--zw-bg-card) 0%, var(--zw-bg-elevated) 55%, var(--zw-green-soft) 100%);
            border: 1px solid var(--zw-border);
            border-left: 4px solid var(--zw-green);
            border-radius: var(--zw-radius-card);
            padding: 16px 22px;
            margin-bottom: 0.95rem;
            box-shadow: var(--zw-shadow-card);
            animation: zw-fade-up 0.26s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}
        .zw-welcome-grid {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 14px 24px;
        }}
        .zw-welcome-eyebrow {{
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--zw-green-text);
            margin: 0 0 3px 0;
        }}
        .zw-welcome-title {{
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 1.28rem;
            font-weight: 800;
            color: var(--zw-text-primary);
            margin: 0 0 4px 0;
            letter-spacing: -0.02em;
            line-height: 1.25;
        }}
        .zw-welcome-sub {{
            font-size: 0.89rem;
            color: var(--zw-text-secondary);
            margin: 0;
            line-height: 1.45;
        }}
        .zw-welcome-badges {{
            display: flex;
            gap: 10px;
            align-items: center;
            flex-wrap: wrap;
        }}
        .zw-section-header {{
            margin-top: 1.15rem;
            margin-bottom: 0.55rem;
        }}
        .zw-section-title {{
            font-size: 1.1rem;
            font-weight: 750;
            color: var(--zw-text-primary);
            letter-spacing: -0.015em;
            margin: 0 0 2px 0;
            line-height: 1.3;
        }}
        .zw-section-sub {{
            font-size: 0.86rem;
            color: var(--zw-text-secondary);
            margin: 0;
            line-height: 1.42;
        }}
        .zw-scope-note {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 10px;
            padding: 9px 13px;
            font-size: 0.84rem;
            color: var(--zw-text-secondary);
            line-height: 1.4;
        }}
        .zw-alert-strip {{
            background-color: var(--zw-bg-card);
            border: 1px solid var(--zw-border);
            border-radius: var(--zw-radius-card);
            padding: 12px 18px;
            margin-bottom: 10px;
            box-shadow: var(--zw-shadow-card);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px 16px;
        }}
        .zw-alert-strip-left {{
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}
        .zw-alert-strip-title {{
            font-size: 0.94rem;
            font-weight: 700;
            color: var(--zw-text-primary);
            font-variant-numeric: tabular-nums;
        }}
        .zw-alert-strip-pills {{
            display: flex;
            gap: 7px;
            align-items: center;
            flex-wrap: wrap;
        }}
        .zw-card {{
            background-color: var(--zw-bg-card);
            border: 1px solid var(--zw-border);
            border-radius: var(--zw-radius-card);
            padding: 15px 18px;
            margin-bottom: 10px;
            box-shadow: var(--zw-shadow-card);
            max-width: 100%;
            box-sizing: border-box;
            overflow-wrap: anywhere;
            word-break: break-word;
            animation: zw-fade-up 0.24s cubic-bezier(0.22, 1, 0.36, 1) both;
            transition: box-shadow 0.18s ease, border-color 0.18s ease, transform 0.18s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        .zw-card:hover {{
            box-shadow: var(--zw-shadow-hover);
            border-color: var(--zw-border-strong);
            transform: translateY(-1px);
        }}
        .zw-card-urgent {{
            border-left: 3.5px solid var(--zw-critical);
        }}
        .zw-card-warning {{
            border-left: 3.5px solid var(--zw-warning);
        }}
        .zw-card-healthy {{
            border-left: 3.5px solid var(--zw-green);
        }}
        .zw-card-info {{
            border-left: 3.5px solid var(--zw-info);
            background-color: var(--zw-bg-elevated);
        }}
        .zw-card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px 12px;
        }}
        .zw-card-title {{
            font-size: 0.99rem;
            font-weight: 700;
            color: var(--zw-text-primary);
            line-height: 1.35;
        }}
        .zw-card-body {{
            font-size: 0.9rem;
            color: var(--zw-text-secondary);
            margin-top: 6px;
            line-height: 1.48;
        }}
        .zw-card-body strong {{
            color: var(--zw-text-primary);
        }}
        .zw-card-action {{
            font-size: 0.89rem;
            font-weight: 600;
            color: var(--zw-text-primary);
            background-color: var(--zw-green-soft);
            border: 1px solid var(--zw-border);
            border-left: 3px solid var(--zw-green);
            border-radius: 8px;
            padding: 7px 11px;
            margin-top: 9px;
            line-height: 1.44;
        }}
        .zw-card-meta {{
            display: flex;
            gap: 20px;
            flex-wrap: wrap;
            margin-top: 10px;
            padding-top: 8px;
            border-top: 1px solid var(--zw-border);
            font-size: 0.88rem;
            color: var(--zw-text-secondary);
        }}
        .zw-card-meta strong {{
            color: var(--zw-text-primary);
        }}
        .zw-benefit-highlight {{
            color: var(--zw-green-text);
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }}
        .zw-stat-value {{
            font-size: 1.42rem;
            font-weight: 800;
            color: var(--zw-text-primary);
            font-variant-numeric: tabular-nums;
            margin: 6px 0;
        }}
        .zw-review-meta {{
            font-size: 0.83rem;
            color: var(--zw-text-secondary);
            margin-top: 5px;
        }}
        .zw-review-meta strong {{
            color: var(--zw-text-primary);
        }}
        .zw-review-subnote {{
            font-size: 0.79rem;
            color: var(--zw-text-muted);
            margin-top: 3px;
        }}

        /* High-Contrast Semantic Status Badges */
        .zw-badge {{
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.01em;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }}
        .zw-badge-red {{
            background: {p.badge_red_bg};
            color: {p.badge_red_fg};
            border: 1px solid {p.badge_red_border};
        }}
        .zw-badge-amber {{
            background: {p.badge_amber_bg};
            color: {p.badge_amber_fg};
            border: 1px solid {p.badge_amber_border};
        }}
        .zw-badge-green {{
            background: {p.badge_green_bg};
            color: {p.badge_green_fg};
            border: 1px solid {p.badge_green_border};
        }}
        .zw-badge-blue {{
            background: {p.badge_blue_bg};
            color: {p.badge_blue_fg};
            border: 1px solid {p.badge_blue_border};
        }}
        .zw-badge-teal {{
            background: {p.badge_teal_bg};
            color: {p.badge_teal_fg};
            border: 1px solid {p.badge_teal_border};
        }}
        .zw-badge-purple {{
            background: {p.badge_purple_bg};
            color: {p.badge_purple_fg};
            border: 1px solid {p.badge_purple_border};
        }}
        .zw-badge-slate {{
            background: {p.badge_slate_bg};
            color: {p.badge_slate_fg};
            border: 1px solid {p.badge_slate_border};
        }}

        /* AI Recommendations: 5-Agent Roster, Governance Bar, Impact Grid & Decision Bar */
        .zw-governance-bar {{
            background-color: var(--zw-bg-card);
            border: 1px solid var(--zw-border);
            border-left: 4px solid var(--zw-green);
            border-radius: var(--zw-radius-card);
            padding: 13px 18px;
            margin-top: 0.25rem;
            margin-bottom: 0.95rem;
            box-shadow: var(--zw-shadow-card);
        }}
        .zw-governance-steps {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 12px;
            margin-top: 8px;
        }}
        .zw-governance-step {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 10px;
            padding: 9px 12px;
            font-size: 0.82rem;
            color: var(--zw-text-secondary);
            line-height: 1.42;
        }}
        .zw-governance-step strong {{
            display: block;
            color: var(--zw-text-primary);
            font-size: 0.84rem;
            margin-bottom: 2px;
        }}
        .zw-agent-roster-grid {{
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 10px;
            margin-top: 0.55rem;
            margin-bottom: 1rem;
        }}
        .zw-agent-tile {{
            background-color: var(--zw-bg-card);
            border: 1px solid var(--zw-border);
            border-radius: 11px;
            padding: 11px 12px;
            box-shadow: var(--zw-shadow-card);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 6px;
        }}
        .zw-agent-tile-desc {{
            font-size: 0.78rem;
            color: var(--zw-text-secondary);
            line-height: 1.35;
        }}
        .zw-agent-tile-counts {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.76rem;
            color: var(--zw-text-muted);
            font-variant-numeric: tabular-nums;
            padding-top: 5px;
            border-top: 1px solid var(--zw-border);
        }}
        .zw-agent-tile-counts strong {{
            color: var(--zw-text-primary);
        }}
        .zw-filter-summary-bar {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 10px;
            padding: 8px 14px;
            margin-top: 0.15rem;
            margin-bottom: 0.85rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px 16px;
            font-size: 0.83rem;
            color: var(--zw-text-secondary);
            font-variant-numeric: tabular-nums;
        }}
        .zw-filter-summary-bar strong {{
            color: var(--zw-text-primary);
        }}
        .zw-rec-card {{
            margin-bottom: 6px !important;
        }}
        .zw-rec-top-meta {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 6px 10px;
            margin-bottom: 8px;
        }}
        .zw-rec-context-chips {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px 14px;
            margin-top: 4px;
            font-size: 0.82rem;
            color: var(--zw-text-secondary);
        }}
        .zw-rec-context-chips strong {{
            color: var(--zw-text-primary);
        }}
        .zw-rec-impact-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 8px;
            margin-top: 10px;
            padding-top: 10px;
            border-top: 1px solid var(--zw-border);
        }}
        .zw-rec-impact-cell {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 8px;
            padding: 7px 10px;
        }}
        .zw-rec-impact-label {{
            font-size: 0.72rem;
            font-weight: 600;
            color: var(--zw-text-muted);
            text-transform: uppercase;
            letter-spacing: 0.03em;
            line-height: 1.25;
        }}
        .zw-rec-impact-val {{
            font-size: 0.88rem;
            font-weight: 700;
            color: var(--zw-text-primary);
            font-variant-numeric: tabular-nums;
            margin-top: 2px;
            line-height: 1.3;
        }}
        .zw-rec-impact-val-green {{
            color: var(--zw-green-text);
        }}
        .zw-decision-audit-bar {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 10px;
            padding: 9px 13px;
            margin-bottom: 10px;
        }}
        .zw-rec-divider {{
            margin: 4px 0 14px 0;
            border-bottom: 1px solid var(--zw-border);
        }}
        .zw-tier-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-top: 0.45rem;
            margin-bottom: 0.95rem;
        }}
        .zw-tier-card {{
            background-color: var(--zw-bg-card);
            border: 1px solid var(--zw-border);
            border-radius: 11px;
            padding: 11px 14px;
            box-shadow: var(--zw-shadow-card);
            display: flex;
            flex-direction: column;
            gap: 4px;
        }}
        .zw-tier-count {{
            font-size: 1.28rem;
            font-weight: 800;
            color: var(--zw-text-primary);
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }}
        .zw-tier-sub {{
            font-size: 0.77rem;
            color: var(--zw-text-secondary);
            line-height: 1.35;
        }}
        .zw-legend-strip {{
            background-color: var(--zw-bg-elevated);
            border: 1px solid var(--zw-border);
            border-radius: 10px;
            padding: 9px 14px;
            margin-top: 0.2rem;
            margin-bottom: 0.65rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px 18px;
            font-size: 0.82rem;
            color: var(--zw-text-secondary);
        }}
        .zw-legend-strip strong {{
            color: var(--zw-text-primary);
        }}
        .zw-benchmark-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 10px;
            margin-top: 0.35rem;
            margin-bottom: 0.95rem;
        }}

        /* Empty States */
        .zw-empty-state {{
            background-color: var(--zw-bg-card);
            border: 1.5px dashed var(--zw-green);
            border-radius: 14px;
            padding: 26px 24px;
            text-align: center;
            margin: 12px 0;
            box-shadow: var(--zw-shadow-card);
        }}
        .zw-empty-title {{
            font-size: 1.06rem;
            font-weight: 700;
            color: var(--zw-text-primary);
            margin-bottom: 4px;
        }}
        .zw-empty-sub {{
            font-size: 0.91rem;
            color: var(--zw-text-secondary);
        }}

        /* Responsive Laptop & Compact Screen Refinements */
        @media (max-width: 1100px) {{
            .block-container {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            div[data-testid="stMetric"] {{
                padding: 13px 14px !important;
                min-height: 108px;
            }}
            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] > div {{
                font-size: 1.32rem !important;
            }}
            .zw-agent-roster-grid {{
                grid-template-columns: repeat(3, minmax(0, 1fr));
            }}
            .zw-rec-impact-grid,
            .zw-tier-grid,
            .zw-benchmark-grid {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}
        }}
        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 2.5rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }}
            div[data-testid="stHorizontalBlock"] {{
                flex-wrap: wrap !important;
                gap: 0.55rem !important;
            }}
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {{
                flex: 1 1 100% !important;
                width: 100% !important;
            }}
            div[data-testid="column"]:has(#zw-login-toggle-anchor) div[data-testid="stCheckbox"] {{
                justify-content: flex-start !important;
            }}
            .zw-governance-steps,
            .zw-agent-roster-grid,
            .zw-rec-impact-grid,
            .zw-tier-grid,
            .zw-benchmark-grid {{
                grid-template-columns: 1fr;
            }}
            .zw-auth-hero {{
                padding: 13px 16px 12px 16px;
            }}
            .zw-auth-hero-title {{
                font-size: 1.2rem;
            }}
            .zw-welcome-title {{
                font-size: 1.15rem;
            }}
            .zw-card {{
                padding: 14px 15px;
            }}
            .zw-badge {{
                white-space: normal;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return p


def _compact_html(raw_html: str) -> str:
    """Strip per-line indentation and blank lines so CommonMark never splits HTML into `<pre><code>` blocks."""
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def render_welcome_banner(
    store_title: str,
    latest_date: str,
    role_label: str | None = None,
) -> None:
    """Render a refined theme-adaptive SaaS store identity banner at the top of the workspace."""
    safe_store = html.escape(store_title)
    safe_date = html.escape(latest_date)
    logo_html = get_brand_logo_html(size=32)
    role_badge = (
        f'<span class="zw-badge zw-badge-green">🛡️ {html.escape(role_label)}</span>'
        if role_label
        else ""
    )
    st.markdown(
        _compact_html(
            f"""
            <div class="zw-welcome-banner">
                <div class="zw-welcome-grid">
                    <div>
                        <p class="zw-welcome-eyebrow">Perishables Operations &amp; Freshness Intelligence</p>
                        <p class="zw-welcome-title"><span class="zw-brand-logo-wrap">{logo_html}</span><span>Zero-Waste Grocery — {safe_store}</span></p>
                        <p class="zw-welcome-sub">
                            Keep shelves fresh, prevent food waste before expiry, and protect daily store profit.
                        </p>
                    </div>
                    <div class="zw-welcome-badges">
                        {role_badge}
                        <span class="zw-badge zw-badge-slate">📅 Snapshot: {safe_date}</span>
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    """Render a consistently spaced section heading and optional subtitle."""
    safe_title = html.escape(title, quote=False).replace("&amp; ", "& ")
    safe_sub = html.escape(subtitle, quote=False).replace("&amp; ", "& ")
    sub_html = f'<p class="zw-section-sub">{safe_sub}</p>' if subtitle else ""
    st.markdown(
        _compact_html(
            f"""
            <div class="zw-section-header">
                <h3 class="zw-section-title">{safe_title}</h3>
                {sub_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_info_notice(title: str, body_html: str) -> None:
    """Render a theme-adaptive informational governance banner."""
    st.markdown(
        _compact_html(
            f"""
            <div class="zw-card zw-card-info" style="padding:13px 18px;margin-bottom:14px;">
                <div class="zw-card-body" style="margin-top:0;">
                    <strong>ℹ️ {html.escape(title)}:</strong> {body_html}
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_alert_summary_strip(counts: dict[str, int]) -> None:
    """Render a well-aligned, structured summary bar for the 4 alert categories on Overview."""
    total = int(counts.get("total", 0))
    crit = int(counts.get("critical", 0))
    low_c = int(counts.get("low_inventory", 0))
    exc_c = int(counts.get("excess_inventory", 0))
    exp_c = int(counts.get("near_expiry", 0))
    dem_c = int(counts.get("increasing_demand", 0))

    urgent_cls = "zw-badge-red" if crit > 0 else "zw-badge-green"
    urgent_txt = f"● {crit} Urgent Today" if crit > 0 else "● 0 Urgent"

    st.markdown(
        _compact_html(
            f"""
            <div class="zw-alert-strip">
                <div class="zw-alert-strip-left">
                    <span class="zw-alert-strip-title">🔔 Active Store Alerts ({total})</span>
                    <span class="zw-badge {urgent_cls}">{urgent_txt}</span>
                </div>
                <div class="zw-alert-strip-pills">
                    <span class="zw-badge zw-badge-slate">🚨 Low Stock: {low_c}</span>
                    <span class="zw-badge zw-badge-slate">📦 Excess Stock: {exc_c}</span>
                    <span class="zw-badge zw-badge-slate">⏰ Near-Expiry: {exp_c}</span>
                    <span class="zw-badge zw-badge-slate">📈 Rising Demand: {dem_c}</span>
                </div>
            </div>
            """
        ),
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
    *,
    store_name: str = "",
    product_category: str = "",
) -> None:
    """Render an intelligent plain-language alert card with distinct severity pills and store/category context."""
    sev_upper = str(severity).upper()
    if sev_upper == "CRITICAL":
        card_cls = "zw-card-urgent"
        sev_badge = '<span class="zw-badge zw-badge-red">● Urgent</span>'
    elif sev_upper == "WARNING":
        card_cls = "zw-card-warning"
        sev_badge = '<span class="zw-badge zw-badge-amber">● Needs Attention</span>'
    else:
        card_cls = "zw-card-healthy"
        sev_badge = '<span class="zw-badge zw-badge-green">● Watch</span>'

    cat_low = category_label.lower()
    if "low" in cat_low:
        cat_cls = "zw-badge-purple"
    elif "excess" in cat_low:
        cat_cls = "zw-badge-blue"
    elif "expiry" in cat_low:
        cat_cls = "zw-badge-amber"
    else:
        cat_cls = "zw-badge-teal"

    ctx_chips: list[str] = []
    if store_name:
        ctx_chips.append(f"<span>🏪 <strong>Store:</strong> {html.escape(store_name)}</span>")
    if product_category:
        ctx_chips.append(f"<span>🏷️ <strong>Category:</strong> {html.escape(product_category)}</span>")
    ctx_html = f'<div class="zw-rec-context-chips">{"".join(ctx_chips)}</div>' if ctx_chips else ""

    st.markdown(
        _compact_html(
            f"""
            <div class="zw-card {card_cls}">
                <div class="zw-card-header">
                    <div class="zw-card-title">{html.escape(icon)} {html.escape(headline)}</div>
                    <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;">
                        <span class="zw-badge {cat_cls}">{html.escape(category_label)}</span>
                        <span class="zw-badge zw-badge-slate">{html.escape(metric_badge)}</span>
                        {sev_badge}
                    </div>
                </div>
                {ctx_html}
                <div class="zw-card-body">{html.escape(message)}</div>
                <div class="zw-card-action">👉 <strong>Recommended Action:</strong> {html.escape(recommended_action)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_risk_tier_strip(
    red_cnt: int,
    orange_cnt: int,
    yellow_cnt: int,
    green_cnt: int,
) -> None:
    """Render a 4-tier visual summary clearly distinguishing Critical, High, Medium, and Low risk pairs."""
    st.markdown(
        _compact_html(
            f"""
            <div class="zw-tier-grid">
                <div class="zw-tier-card zw-card-urgent">
                    <div><span class="zw-badge zw-badge-red">● Critical Risk (RED)</span></div>
                    <div class="zw-tier-count">{int(red_cnt)} SKUs</div>
                    <div class="zw-tier-sub">Imminent spoilage or stockout exposure in 7d simulation</div>
                </div>
                <div class="zw-tier-card zw-card-warning">
                    <div><span class="zw-badge zw-badge-amber">● High Risk (ORANGE)</span></div>
                    <div class="zw-tier-count">{int(orange_cnt)} SKUs</div>
                    <div class="zw-tier-sub">Elevated waste or shelf-gap probability requiring action</div>
                </div>
                <div class="zw-tier-card">
                    <div><span class="zw-badge zw-badge-blue">● Medium Risk (YELLOW)</span></div>
                    <div class="zw-tier-count">{int(yellow_cnt)} SKUs</div>
                    <div class="zw-tier-sub">Moderate variance — monitor FEFO rotation &amp; order cycle</div>
                </div>
                <div class="zw-tier-card zw-card-healthy">
                    <div><span class="zw-badge zw-badge-green">● Low Risk (GREEN)</span></div>
                    <div class="zw-tier-count">{int(green_cnt)} SKUs</div>
                    <div class="zw-tier-sub">Balanced shelf stock and freshness cover across 7 days</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_fefo_batch_card(
    batch_id: str,
    product_name: str,
    category: str,
    store_name: str,
    qty_units: float,
    received_date: str,
    expiry_date: str,
    days_to_expiry: int,
    at_risk_inr: float,
    action_text: str,
) -> None:
    """Render a high-clarity FEFO expiring batch card highlighting shelf life and recommended action."""
    dte = int(days_to_expiry)
    if dte <= 1:
        card_cls = "zw-card-urgent"
        urg_badge = (
            '<span class="zw-badge zw-badge-red">● Critical • Expires Today</span>'
            if dte <= 0
            else '<span class="zw-badge zw-badge-red">● Critical • Expires Tomorrow</span>'
        )
    elif dte == 2:
        card_cls = "zw-card-warning"
        urg_badge = '<span class="zw-badge zw-badge-amber">● High Risk • 2 Days Left</span>'
    else:
        card_cls = ""
        urg_badge = f'<span class="zw-badge zw-badge-blue">● Medium • {dte} Days Left</span>'

    st.markdown(
        _compact_html(
            f"""
            <div class="zw-card {card_cls}">
                <div class="zw-card-header">
                    <div class="zw-card-title">🥬 {html.escape(product_name)} — {html.escape(store_name)}</div>
                    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
                        {urg_badge}
                        <span class="zw-badge zw-badge-slate">{format_inr(at_risk_inr)} at risk</span>
                    </div>
                </div>
                <div class="zw-rec-context-chips">
                    <span>🏷️ <strong>Batch:</strong> {html.escape(batch_id)}</span>
                    <span>📦 <strong>Qty:</strong> {qty_units:,.0f} units ({html.escape(category)})</span>
                    <span>📅 <strong>Received:</strong> {html.escape(received_date)} → <strong>Expires:</strong> {html.escape(expiry_date)}</span>
                </div>
                <div class="zw-card-action">👉 <strong>FEFO Action:</strong> {html.escape(action_text)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_legend_strip(items: list[tuple[str, str]], note: str = "") -> None:
    """Render a compact horizontal legend bar distinguishing observed data from projections."""
    parts = [
        f"<span><strong>{html.escape(label)}:</strong> {html.escape(desc)}</span>"
        for label, desc in items
    ]
    if note:
        parts.append(f'<span style="margin-left:auto;">{html.escape(note)}</span>')
    st.markdown(
        _compact_html(f'<div class="zw-legend-strip">{"".join(parts)}</div>'),
        unsafe_allow_html=True,
    )


def render_benchmark_strip(items: list[tuple[str, str, str]]) -> None:
    """Render a 4-cell secondary KPI strip `[(label, value, subnote), ...]` for observed vs. model benchmarks."""
    cells = "".join(
        f'<div class="zw-tier-card">'
        f'<div class="zw-rec-impact-label">{html.escape(lbl)}</div>'
        f'<div class="zw-tier-count" style="font-size:1.15rem;margin-top:2px;">{html.escape(val)}</div>'
        f'<div class="zw-tier-sub">{html.escape(sub)}</div>'
        f"</div>"
        for lbl, val, sub in items
    )
    st.markdown(f'<div class="zw-benchmark-grid">{cells}</div>', unsafe_allow_html=True)


def render_user_registration_card(
    full_name: str,
    username: str,
    email: str,
    store_name: str,
    created_at: str,
    status: str = "PENDING",
) -> None:
    """Render a theme-adaptive SaaS review card for pending store manager account registrations."""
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
        _compact_html(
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
            """
        ),
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, subtitle: str) -> None:
    """Render a clear theme-adaptive empty state when there are no issues."""
    st.markdown(
        _compact_html(
            f"""
            <div class="zw-empty-state">
                <div class="zw-empty-title">✅ {html.escape(title)}</div>
                <div class="zw-empty-sub">{html.escape(subtitle)}</div>
            </div>
            """
        ),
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
        _compact_html(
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
            """
        ),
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
        _compact_html(
            f"""
            <div class="zw-card {card_cls}">
                <div class="zw-card-header">
                    <span class="zw-card-title">{html.escape(product_name)}</span>
                    <span class="zw-badge {badge_cls}">{html.escape(badge_text)}</span>
                </div>
                <div class="zw-card-body">{detail_text}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


AGENT_IDENTITY_SPECS: dict[str, dict[str, str]] = {
    "demand": {
        "name": "Demand Agent",
        "icon": "📈",
        "badge_cls": "zw-badge-teal",
        "description": "Demand forecasting and rising demand",
    },
    "freshness": {
        "name": "Freshness Agent",
        "icon": "🥬",
        "badge_cls": "zw-badge-green",
        "description": "Shelf-life and expiry risk",
    },
    "transfer": {
        "name": "Transfer Agent",
        "icon": "🚚",
        "badge_cls": "zw-badge-blue",
        "description": "Inter-store stock redistribution",
    },
    "markdown": {
        "name": "Markdown Agent",
        "icon": "🏷️",
        "badge_cls": "zw-badge-amber",
        "description": "Discount recommendations",
    },
    "replenishment": {
        "name": "Replenishment Agent",
        "icon": "📦",
        "badge_cls": "zw-badge-purple",
        "description": "Inventory replenishment",
    },
}


def get_agent_identity(agent_role: str) -> dict[str, str]:
    """Return canonical display name, icon, badge class, and description for one of the 5 AI agents."""
    key = str(agent_role or "").strip().lower()
    return AGENT_IDENTITY_SPECS.get(
        key,
        {
            "name": "Demand Agent",
            "icon": "📈",
            "badge_cls": "zw-badge-teal",
            "description": "Demand forecasting and rising demand",
        },
    )


def render_governance_workflow_banner() -> None:
    """Render the 3-step Human-in-the-Loop AI authorization & staff execution governance banner."""
    st.markdown(
        """
        <div class="zw-governance-bar">
            <div class="zw-card-header">
                <div class="zw-card-title" style="font-size:0.95rem;">
                    🛡️ Human-in-the-Loop AI Governance &amp; Store Execution Protocol
                </div>
                <span class="zw-badge zw-badge-green">Advisory Mode • Human Supervised</span>
            </div>
            <div class="zw-governance-steps">
                <div class="zw-governance-step">
                    <strong>1. AI Agents Generate Advisories</strong>
                    Five specialized Gemini agents &amp; deterministic validators analyze forecasts, FEFO batches, and risk to propose bounded actions.
                </div>
                <div class="zw-governance-step">
                    <strong>2. Managers Review &amp; Authorize</strong>
                    Clicking <em>Approve</em> or <em>Reject</em> records manager authorization and reviewer identity in the audit log only.
                </div>
                <div class="zw-governance-step">
                    <strong>3. Store Staff Execute Physically</strong>
                    Physical inter-store transfers, POS/shelf price discounts, and supplier purchase orders must still be carried out by store staff.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_roster_strip(
    total_by_role: dict[str, int],
    pending_by_role: dict[str, int],
) -> None:
    """Render a 5-card strip visually distinguishing all five specialized AI agents."""
    tiles_html: list[str] = []
    for role_key in ("demand", "freshness", "transfer", "markdown", "replenishment"):
        spec = AGENT_IDENTITY_SPECS[role_key]
        tot = int(total_by_role.get(role_key, 0))
        pnd = int(pending_by_role.get(role_key, 0))
        tiles_html.append(
            f'<div class="zw-agent-tile">'
            f'<div><span class="zw-badge {spec["badge_cls"]}">{spec["icon"]} {html.escape(spec["name"])}</span></div>'
            f'<div class="zw-agent-tile-desc">{html.escape(spec["description"])}</div>'
            f'<div class="zw-agent-tile-counts">'
            f"<span><strong>{tot}</strong> advisories</span>"
            f"<span><strong>{pnd}</strong> pending</span>"
            f"</div>"
            f"</div>"
        )
    st.markdown(
        f'<div class="zw-agent-roster-grid">{"".join(tiles_html)}</div>',
        unsafe_allow_html=True,
    )


def classify_recommendation_priority(row: Any, params: dict[str, Any]) -> str:
    """Deterministically classify a recommendation into `'URGENT'`, `'HIGH'`, or `'STANDARD'`."""
    act = str(row.get("action_type", "")).upper()
    role = str(row.get("agent_role", "")).lower()
    benefit = float(row.get("expected_recovery_value", 0.0) or 0.0)
    dte = int(params.get("days_to_expiry", params.get("days_to_expiry_now", 99)) or 99)

    if (
        dte <= 1
        or benefit >= 250.0
        or "RESCUE" in act
        or "EXPEDITE" in act
        or (role == "markdown" and dte <= 2)
    ):
        return "URGENT"
    if (
        dte <= 3
        or benefit >= 50.0
        or role in {"transfer", "markdown", "replenishment"}
        or "SURGE" in act
    ):
        return "HIGH"
    return "STANDARD"


def build_recommendation_title(row: Any, params: dict[str, Any]) -> str:
    """Build a concise, executive action title for a recommendation card."""
    role = str(row.get("agent_role", "")).lower()
    act = str(row.get("action_type", "")).upper()
    prod = str(row.get("product_name", "Product"))
    store = str(row.get("store_name", "Store"))

    if role == "transfer":
        qty = float(params.get("transfer_qty", row.get("expected_waste_reduction_units", 0) or 0))
        src = str(params.get("source_store_name", store))
        dst = str(params.get("target_store_name", "Receiving Store"))
        return f"Redistribute {qty:.0f} Units of {prod}: {src} → {dst}"
    if role == "markdown":
        disc = float(params.get("recommended_discount_pct", 0.2) or 0.2) * 100.0
        return f"Apply {disc:.0f}% Clearance Discount on {prod} — {store}"
    if role == "replenishment":
        rec_q = float(params.get("recommended_order_qty", 0) or 0)
        if "HOLD" in act or rec_q == 0:
            return f"Hold Next Supplier Delivery for {prod} — {store}"
        if "REDUCE" in act:
            return f"Reduce Next {prod} Order to {rec_q:.0f} Units — {store}"
        return f"Replenish {rec_q:.0f} Fresh Units of {prod} — {store}"
    if role == "freshness":
        if "RESCUE" in act:
            return f"Immediate Front-Counter Clearance / Food Rescue for {prod} — {store}"
        return f"Prioritize Earliest-Expiry FEFO Batch of {prod} — {store}"
    if "SURGE" in act:
        return f"Prepare Shelf Buffer for Rising {prod} Demand — {store}"
    if "SOFTENING" in act:
        return f"Temper Ordering for Slower {prod} Demand — {store}"
    return f"Monitor 7-Day Demand Uncertainty for {prod} — {store}"


def build_recommendation_impact_metrics(
    row: Any,
    params: dict[str, Any],
) -> list[tuple[str, str, bool]]:
    """Extract 4 structured `(label, formatted_value, highlight_green)` impact cells from real data."""
    role = str(row.get("agent_role", "")).lower()
    benefit = float(row.get("expected_recovery_value", 0.0) or 0.0)
    waste_u = float(row.get("expected_waste_reduction_units", 0.0) or 0.0)
    benefit_str = f"{format_inr(benefit)} (est.)" if benefit > 0 else "Risk mitigation"

    if role == "transfer":
        t_qty = float(params.get("transfer_qty", waste_u) or 0.0)
        src_qty = float(params.get("source_batch_qty_on_hand", t_qty) or 0.0)
        dte_now = int(params.get("days_to_expiry_now", 2) or 2)
        exp_dt = str(params.get("batch_expiry_date", "—") or "—")
        t_cost = float(params.get("total_transfer_cost_inr", 0.0) or 0.0)
        return [
            ("Transfer Quantity", f"{t_qty:.0f} of {src_qty:.0f} units", False),
            ("Batch Expiry", f"{dte_now}d left ({exp_dt})", False),
            ("Est. Logistics Cost", format_inr(t_cost), False),
            ("Projected Net Benefit", benefit_str, benefit > 0),
        ]

    if role == "markdown":
        elig = float(params.get("eligible_units", 0.0) or 0.0)
        dte = int(params.get("days_to_expiry", 1) or 1)
        exp_dt = str(params.get("expiry_date", "—") or "—")
        cur_p = float(params.get("current_price", 0.0) or 0.0)
        new_p = float(params.get("discounted_price", 0.0) or 0.0)
        disc = float(params.get("recommended_discount_pct", 0.0) or 0.0) * 100.0
        return [
            ("Eligible Stock", f"{elig:.0f} units", False),
            ("Expiry Horizon", f"{dte}d left ({exp_dt})", False),
            ("Markdown Price", f"{format_inr(cur_p)} → {format_inr(new_p)} (-{disc:.0f}%)", False),
            ("Projected Net Benefit", benefit_str, benefit > 0),
        ]

    if role == "replenishment":
        cur_s = float(params.get("current_active_stock", 0.0) or 0.0)
        rec_q = float(params.get("recommended_order_qty", 0.0) or 0.0)
        base_q = float(params.get("baseline_policy_order_qty", 0.0) or 0.0)
        arr_dt = str(params.get("arrival_date", "Next cycle") or "Next cycle")
        so_prob = float(params.get("policy_stockout_prob", 0.0) or 0.0) * 100.0
        sp_prob = float(params.get("policy_spoilage_prob", 0.0) or 0.0) * 100.0
        return [
            ("Current Shelf Stock", f"{cur_s:.0f} units", False),
            ("Replenishment Qty", f"{rec_q:.0f} units (policy {base_q:.0f})", False),
            ("Arrival & Risk (Sim)", f"{arr_dt} • SO {so_prob:.0f}% / Sp {sp_prob:.0f}%", False),
            ("Projected Benefit", benefit_str if benefit > 0 else f"~{waste_u:.1f}u waste avoided", benefit > 0),
        ]

    if role == "freshness":
        qty = float(params.get("quantity_on_hand", 0.0) or 0.0)
        dte = int(params.get("days_to_expiry", 1) or 1)
        exp_dt = str(params.get("expiry_date", "—") or "—")
        sp_prob = float(params.get("spoilage_probability", 0.0) or 0.0) * 100.0
        unsold = float(params.get("projected_unsold_units", 0.0) or 0.0)
        return [
            ("Batch Quantity", f"{qty:.0f} units on shelf", False),
            ("Expiry Date", f"{dte}d left ({exp_dt})", False),
            ("Spoilage Risk (Sim)", f"{sp_prob:.1f}% ({unsold:.0f}u at risk)", False),
            ("Projected Benefit", benefit_str if benefit > 0 else "FEFO shelf protection", benefit > 0),
        ]

    # Demand Agent
    p10 = float(params.get("p10_7d_total", 0.0) or 0.0)
    p50 = float(params.get("p50_7d_total", 0.0) or 0.0)
    p90 = float(params.get("p90_7d_total", 0.0) or 0.0)
    ratio = float(params.get("forecast_vs_recent_ratio", 1.0) or 1.0)
    pct = (ratio - 1.0) * 100.0
    so_days = int(params.get("recent_7d_stockout_days", 0) or 0)
    return [
        ("Expected 7d Sales", f"~{p50:.0f} units (P50)", False),
        ("7d Forecast Range", f"{p10:.0f}–{p90:.0f} units", False),
        ("Velocity vs. 14d", f"{pct:+.0f}% ({so_days}d stockouts)", False),
        ("Projected Impact", "Demand & stockout guard", False),
    ]


def render_recommendation_card(
    header_title: str,
    category_label: str,
    status: str,
    problem_text: str,
    action_text: str,
    qty_text: str,
    benefit_inr: float,
    *,
    agent_role: str = "",
    product_name: str = "",
    product_category: str = "",
    store_name: str = "",
    batch_id: str = "",
    recommendation_id: str = "",
    priority_level: str = "",
    generation_source: str = "",
    confidence: float = 0.0,
    impact_metrics: list[tuple[str, str, bool]] | None = None,
) -> None:
    """Render an executive AI recommendation card with agent identity, impact grid, and status badges."""
    status_norm = status.upper()
    if status_norm == "PENDING":
        status_badge = '<span class="zw-badge zw-badge-amber">⏳ Waiting for Review</span>'
    elif status_norm == "APPROVED":
        status_badge = '<span class="zw-badge zw-badge-green">✓ Approved</span>'
    else:
        status_badge = '<span class="zw-badge zw-badge-red">✕ Rejected</span>'

    prio_norm = str(priority_level or ("URGENT" if benefit_inr >= 250 else ("HIGH" if benefit_inr > 0 else "STANDARD"))).upper()
    if prio_norm == "URGENT":
        prio_badge = '<span class="zw-badge zw-badge-red">● Urgent Priority</span>'
    elif prio_norm == "HIGH":
        prio_badge = '<span class="zw-badge zw-badge-amber">● High Priority</span>'
    else:
        prio_badge = '<span class="zw-badge zw-badge-slate">● Advisory</span>'

    card_border = (
        "zw-card-healthy"
        if status_norm == "APPROVED"
        else ("zw-card-urgent" if prio_norm == "URGENT" else ("zw-card-warning" if prio_norm == "HIGH" else ""))
    )

    spec = get_agent_identity(agent_role) if agent_role else None
    agent_pill = (
        f'<span class="zw-badge {spec["badge_cls"]}">{spec["icon"]} {html.escape(spec["name"])}</span>'
        if spec is not None
        else ""
    )
    gen_badge = (
        f'<span class="zw-badge zw-badge-slate">✦ Gemini Verified ({confidence * 100:.0f}%)</span>'
        if "gemini" in str(generation_source).lower() and confidence > 0
        else (
            '<span class="zw-badge zw-badge-slate">✦ Gemini Verified</span>'
            if "gemini" in str(generation_source).lower()
            else '<span class="zw-badge zw-badge-slate">⚙️ Policy Validated</span>'
        )
    )

    context_parts: list[str] = []
    if product_name:
        cat_suffix = f" ({html.escape(product_category)})" if product_category else ""
        context_parts.append(f"<span>📦 <strong>Product:</strong> {html.escape(product_name)}{cat_suffix}</span>")
    if store_name:
        context_parts.append(f"<span>🏪 <strong>Store:</strong> {html.escape(store_name)}</span>")
    if batch_id and str(batch_id).upper() != "ALL":
        context_parts.append(f"<span>🏷️ <strong>Batch:</strong> {html.escape(str(batch_id))}</span>")
    if recommendation_id:
        context_parts.append(f"<span>🆔 <strong>ID:</strong> {html.escape(recommendation_id)}</span>")
    context_html = (
        f'<div class="zw-rec-context-chips">{"".join(context_parts)}</div>'
        if context_parts
        else ""
    )

    if impact_metrics:
        cells = "".join(
            f'<div class="zw-rec-impact-cell">'
            f'<div class="zw-rec-impact-label">{html.escape(lbl)}</div>'
            f'<div class="zw-rec-impact-val{" zw-rec-impact-val-green" if hi else ""}">{html.escape(val)}</div>'
            f"</div>"
            for lbl, val, hi in impact_metrics
        )
        impact_html = f'<div class="zw-rec-impact-grid">{cells}</div>'
    else:
        benefit_text = f"{format_inr(benefit_inr)} (est.)" if benefit_inr > 0 else "Prevents waste / empty shelf"
        impact_html = (
            f'<div class="zw-card-meta">'
            f'<div>📦 <strong>Quantity:</strong> {html.escape(qty_text)}</div>'
            f'<div>💰 <strong>Projected Benefit:</strong> <span class="zw-benefit-highlight">{html.escape(benefit_text)}</span></div>'
            f"</div>"
        )

    st.markdown(
        _compact_html(
            f"""
            <div class="zw-card zw-rec-card {card_border}">
                <div class="zw-rec-top-meta">
                    <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;">
                        {agent_pill}
                        <span class="zw-badge zw-badge-slate">{html.escape(category_label)}</span>
                        {gen_badge}
                    </div>
                    <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;">
                        {prio_badge}
                        {status_badge}
                    </div>
                </div>
                <div class="zw-card-title">{html.escape(header_title)}</div>
                {context_html}
                <div class="zw-card-body">
                    <strong>Problem:</strong> {html.escape(problem_text)}
                </div>
                <div class="zw-card-action">
                    <strong>Recommended Action:</strong> {html.escape(action_text)}
                </div>
                {impact_html}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_decision_recorded_bar(
    status: str,
    reviewer_str: str,
    reviewed_at_str: str = "",
) -> None:
    """Render the post-review decision audit badge, reviewer identity, and staff-execution note."""
    status_norm = str(status).upper()
    if status_norm == "APPROVED":
        decision_badge = '<span class="zw-badge zw-badge-green">✓ Decision Recorded: Approved</span>'
        exec_note = (
            '<div class="zw-review-subnote">'
            "Manager authorization recorded — store staff must still physically execute stock transfers, shelf price discounts, or supplier orders."
            "</div>"
        )
    else:
        decision_badge = '<span class="zw-badge zw-badge-red">✕ Decision Recorded: Rejected</span>'
        exec_note = (
            '<div class="zw-review-subnote">'
            "Recommendation declined — no store action authorized."
            "</div>"
        )
    ts_suffix = f" • {html.escape(reviewed_at_str)}" if reviewed_at_str else ""
    by_note = (
        f'<div class="zw-review-meta">'
        f"Reviewed by: <strong>{html.escape(reviewer_str)}</strong>{ts_suffix}</div>"
    )
    st.markdown(
        f'<div class="zw-decision-audit-bar">{decision_badge}{by_note}{exec_note}</div>',
        unsafe_allow_html=True,
    )


def render_comparison_card(
    heading: str,
    stat_text: str,
    body_text: str,
    is_positive: bool,
) -> None:
    """Render a side-by-side restocking comparison card on Performance."""
    p = get_theme_palette()
    card_cls = "zw-card-healthy" if is_positive else "zw-card-urgent"
    accent_color = p.accent_green_text if is_positive else p.color_critical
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
