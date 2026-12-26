"""
Shared dark-navy & emerald visual theme, CSS, card helpers, and Plotly theme
for the HackPreneurs – Smart Retail Waste Management Dashboard.
"""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Exact theme colors: #071A2B, #0C2638, #125B67, #10D977, #39E27A, #5FE04A
BG_MAIN = "#071A2B"
BG_SIDEBAR = "#071A2B"
BG_CARD = "#0C2638"
BG_INPUT = "#0C2638"
BORDER_CARD = "#125B67"
BORDER_TEAL = "#125B67"
EMERALD = "#10D977"
GREEN_PRIMARY = "#10D977"
LIME_ACCENT = "#5FE04A"
ACCENT_BORDER = "#39E27A"
BLUE_SECONDARY = "#38BDF8"
ORANGE_WARN = "#F5A623"
RED_CRIT = "#F05252"
TEXT_MAIN = "#FFFFFF"
TEXT_SECONDARY = "#E6F1FF"


def fmt_date(value) -> str:
    """Format a date-like value as '09 Dec 2026'."""
    ts = pd.to_datetime(value, errors="coerce")
    if pd.isna(ts):
        return "N/A"
    return ts.strftime("%d %b %Y")


def image_to_base64(path: Path) -> str | None:
    """Return base64 data URI for a local image file, or None if missing."""
    if not path.exists():
        return None
    suffix = path.suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/{mime};base64,{data}"


def inject_dashboard_css(sidebar_bg_uri: str | None = None) -> None:
    """Inject global dark-navy CSS covering tables, dropdowns, sidebar, and typography."""
    if sidebar_bg_uri:
        sidebar_bg_css = (
            f"background-image: linear-gradient(180deg, rgba(7, 26, 43, 0.85) 0%, "
            f"rgba(7, 26, 43, 0.86) 55%, rgba(7, 26, 43, 0.88) 100%), "
            f"url('{sidebar_bg_uri}') !important;\n"
            f"background-size: cover !important;\n"
            f"background-position: center !important;\n"
            f"background-repeat: no-repeat !important;"
        )
    else:
        sidebar_bg_css = f"background: {BG_MAIN} !important;"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            font-size: 15px;
            color: {TEXT_MAIN};
            -webkit-font-smoothing: antialiased;
        }}

        /* Full-width dark navy background */
        .stApp {{
            background: radial-gradient(circle at 88% 4%, rgba(32, 201, 151, 0.07), transparent 34%),
                        radial-gradient(circle at 10% 92%, rgba(56, 189, 248, 0.05), transparent 36%),
                        {BG_MAIN};
            color: {TEXT_MAIN};
        }}

        header[data-testid="stHeader"] {{
            background: transparent;
            height: 0.3rem;
        }}
        .block-container {{
            padding-top: 0.75rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 1.3rem !important;
            padding-right: 1.3rem !important;
            max-width: 100% !important;
            width: 100% !important;
        }}
        footer {{
            visibility: hidden;
        }}

        /* Sidebar: scrollable on short screens, 380px wide */
        section[data-testid="stSidebar"] {{
            {sidebar_bg_css}
            border-right: 1px solid {BORDER_TEAL};
            min-width: 380px !important;
            max-width: 380px !important;
            width: 380px !important;
            height: 100vh !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
        }}
        section[data-testid="stSidebar"] > div:first-child {{
            padding: 0.65rem 1rem 1.25rem 1rem !important;
            min-height: 100vh !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: flex-start !important;
            overflow-y: auto !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {{
            height: 1.85rem !important;
            min-height: 1.85rem !important;
            padding: 0.1rem 0.1rem 0 0.1rem !important;
            margin: 0 !important;
            flex: 0 0 auto !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
            padding: 0 !important;
            margin: 0 !important;
            flex: 1 1 auto !important;
            display: flex !important;
            flex-direction: column !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] > div,
        section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] div[data-testid="stVerticalBlock"] {{
            display: flex !important;
            flex-direction: column !important;
            gap: 0 !important;
        }}

        /* Sidebar menu buttons: #0C2638 for ALL 5 (no solid green fill), 64px high, 18px bold, 16px gap */
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:has(button) {{
            flex: 0 0 auto !important;
            margin: 0 0 16px 0 !important;
        }}
        section[data-testid="stSidebar"] div.stButton {{
            margin: 0 !important;
        }}
        section[data-testid="stSidebar"] div.stButton > button,
        section[data-testid="stSidebar"] div.stButton > button[kind="secondary"],
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
            width: 100% !important;
            height: 64px !important;
            min-height: 64px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            text-align: left !important;
            background: {BG_CARD} !important;
            color: {TEXT_MAIN} !important;
            border: 1.5px solid {BORDER_TEAL} !important;
            border-radius: 14px !important;
            padding: 0 1.05rem !important;
            font-weight: 700 !important;
            font-size: 18px !important;
            white-space: nowrap !important;
            margin: 0 !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.28) !important;
            transition: border-color 0.16s ease, box-shadow 0.16s ease !important;
        }}
        section[data-testid="stSidebar"] div.stButton > button p,
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] p {{
            white-space: nowrap !important;
            margin: 0 !important;
            font-size: 18px !important;
            font-weight: 700 !important;
            color: {TEXT_MAIN} !important;
            line-height: 1.2 !important;
            opacity: 1 !important;
            flex: 1 !important;
            text-align: left !important;
        }}
        /* Green line icon on left (via CSS mask/background) & green '>' arrow on right */
        section[data-testid="stSidebar"] div.stButton > button::before {{
            content: "";
            width: 22px;
            height: 22px;
            flex-shrink: 0;
            margin-right: 12px;
            background-color: {EMERALD};
            -webkit-mask-size: contain;
            -webkit-mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-size: contain;
            mask-repeat: no-repeat;
            mask-position: center;
        }}
        section[data-testid="stSidebar"] div.stButton > button::after {{
            content: "›";
            color: {EMERALD};
            font-size: 24px;
            font-weight: 700;
            line-height: 1;
            margin-left: 10px;
            flex-shrink: 0;
        }}
        /* Per-button green line SVG masks (buttons 2..6 in sidebar: 5 nav + 1 logout) */
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:nth-of-type(2) button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 10.5L12 3l9 7.5'/%3E%3Cpath d='M5 9.5V20h14V9.5'/%3E%3Cpath d='M9 20v-6h6v6'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 10.5L12 3l9 7.5'/%3E%3Cpath d='M5 9.5V20h14V9.5'/%3E%3Cpath d='M9 20v-6h6v6'/%3E%3C/svg%3E");
        }}
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:nth-of-type(3) button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 20h18'/%3E%3Cpath d='M6 16v-4'/%3E%3Cpath d='M12 16V9'/%3E%3Cpath d='M18 16v-7'/%3E%3Cpath d='M4 11l6-5 4 3 6-5'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 20h18'/%3E%3Cpath d='M6 16v-4'/%3E%3Cpath d='M12 16V9'/%3E%3Cpath d='M18 16v-7'/%3E%3Cpath d='M4 11l6-5 4 3 6-5'/%3E%3C/svg%3E");
        }}
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:nth-of-type(4) button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3Cpath d='M3.27 6.96L12 12.01l8.73-5.05'/%3E%3Cpath d='M12 22.08V12'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3Cpath d='M3.27 6.96L12 12.01l8.73-5.05'/%3E%3Cpath d='M12 22.08V12'/%3E%3C/svg%3E");
        }}
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:nth-of-type(5) button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='9' cy='20' r='1.5'/%3E%3Ccircle cx='18' cy='20' r='1.5'/%3E%3Cpath d='M2 3h3l2.5 12h11l2.5-8H6.5'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='9' cy='20' r='1.5'/%3E%3Ccircle cx='18' cy='20' r='1.5'/%3E%3Cpath d='M2 3h3l2.5 12h11l2.5-8H6.5'/%3E%3C/svg%3E");
        }}
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:nth-of-type(6) button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M7 19H4.815a1.83 1.83 0 0 1-1.57-.881 1.785 1.785 0 0 1-.004-1.784L7.196 9.5'/%3E%3Cpath d='M11 19h8.203a1.83 1.83 0 0 0 1.556-.89 1.784 1.784 0 0 0 0-1.775l-1.226-2.12'/%3E%3Cpath d='m14 16-3 3 3 3'/%3E%3Cpath d='M8.293 13.596 7.196 9.5 3.1 10.598'/%3E%3Cpath d='m9.344 5.811 1.093-1.892A1.83 1.83 0 0 1 11.985 3a1.784 1.784 0 0 1 1.546.888l3.943 6.843'/%3E%3Cpath d='m13.378 9.633 4.096 1.098 1.097-4.096'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M7 19H4.815a1.83 1.83 0 0 1-1.57-.881 1.785 1.785 0 0 1-.004-1.784L7.196 9.5'/%3E%3Cpath d='M11 19h8.203a1.83 1.83 0 0 0 1.556-.89 1.784 1.784 0 0 0 0-1.775l-1.226-2.12'/%3E%3Cpath d='m14 16-3 3 3 3'/%3E%3Cpath d='M8.293 13.596 7.196 9.5 3.1 10.598'/%3E%3Cpath d='m9.344 5.811 1.093-1.892A1.83 1.83 0 0 1 11.985 3a1.784 1.784 0 0 1 1.546.888l3.943 6.843'/%3E%3Cpath d='m13.378 9.633 4.096 1.098 1.097-4.096'/%3E%3C/svg%3E");
        }}
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:last-of-type button::before {{
            -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4'/%3E%3Cpolyline points='16 17 21 12 16 7'/%3E%3Cline x1='21' y1='12' x2='9' y2='12'/%3E%3C/svg%3E");
            mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4'/%3E%3Cpolyline points='16 17 21 12 16 7'/%3E%3Cline x1='21' y1='12' x2='9' y2='12'/%3E%3C/svg%3E");
        }}
        section[data-testid="stSidebar"] div.stButton > button:hover {{
            background: {BG_CARD} !important;
            border-color: {ACCENT_BORDER} !important;
            box-shadow: 0 0 14px rgba(57, 226, 122, 0.24) !important;
        }}
        /* Selected page: same dark #0C2638 background, NO solid green fill, bright #39E27A border */
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
            background: {BG_CARD} !important;
            color: {TEXT_MAIN} !important;
            border: 2px solid {ACCENT_BORDER} !important;
            box-shadow: 0 0 16px rgba(57, 226, 122, 0.28) !important;
        }}
        section[data-testid="stSidebar"] div.stButton > button[kind="primary"] p {{
            color: {TEXT_MAIN} !important;
            font-weight: 700 !important;
        }}
        /* Compact gap before Logout button */
        section[data-testid="stSidebar"] div[data-testid="stElementContainer"]:last-of-type {{
            margin-top: 14px !important;
            margin-bottom: 12px !important;
        }}

        /* Main-area buttons & download buttons */
        section[data-testid="stMain"] div.stButton > button,
        div.stDownloadButton > button {{
            background: linear-gradient(90deg, {GREEN_PRIMARY} 0%, {EMERALD} 100%) !important;
            color: #04211B !important;
            border: 1px solid {EMERALD} !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            font-size: 15px !important;
            padding: 0.48rem 1.05rem !important;
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.22) !important;
        }}
        section[data-testid="stMain"] div.stButton > button p,
        div.stDownloadButton > button p {{
            color: #04211B !important;
            font-weight: 700 !important;
            font-size: 15px !important;
            margin: 0 !important;
            opacity: 1 !important;
        }}
        section[data-testid="stMain"] div.stButton > button:hover,
        div.stDownloadButton > button:hover {{
            filter: brightness(1.08);
        }}

        /* Dark navy cards for st.container(border=True) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: linear-gradient(160deg, {BG_CARD} 0%, #091E34 100%) !important;
            border: 1px solid {BORDER_TEAL} !important;
            border-radius: 14px !important;
            padding: 0.95rem 1.05rem !important;
            box-shadow: 0 6px 20px rgba(2, 10, 22, 0.34) !important;
        }}

        /* Dark navy dropdowns, text inputs, multiselects & filter text >= 15px */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"] > input,
        .stTextInput input {{
            background-color: {BG_INPUT} !important;
            border-color: {BORDER_TEAL} !important;
            border-radius: 10px !important;
            color: {TEXT_MAIN} !important;
            font-size: 15px !important;
            opacity: 1 !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input,
        div[data-baseweb="select"] svg {{
            color: {TEXT_MAIN} !important;
            fill: {TEXT_MAIN} !important;
            font-size: 15px !important;
            opacity: 1 !important;
        }}
        div[data-baseweb="popover"],
        ul[role="listbox"],
        li[role="option"] {{
            background-color: {BG_INPUT} !important;
            color: {TEXT_MAIN} !important;
            border-color: {BORDER_TEAL} !important;
            font-size: 15px !important;
            opacity: 1 !important;
        }}
        li[role="option"]:hover,
        li[aria-selected="true"] {{
            background-color: rgba(32, 201, 151, 0.24) !important;
            color: {TEXT_MAIN} !important;
        }}
        span[data-baseweb="tag"] {{
            background-color: rgba(32, 201, 151, 0.24) !important;
            border: 1px solid {BORDER_TEAL} !important;
            color: {TEXT_MAIN} !important;
            border-radius: 8px !important;
            font-size: 15px !important;
        }}
        span[data-baseweb="tag"] span {{
            color: {TEXT_MAIN} !important;
            font-size: 15px !important;
            opacity: 1 !important;
        }}
        label, .stSelectbox label, .stMultiSelect label, .stTextInput label, .stSlider label {{
            color: {TEXT_SECONDARY} !important;
            font-size: 15px !important;
            font-weight: 600 !important;
            opacity: 1 !important;
        }}

        /* Dark navy border & >=15px text for dataframes / tables */
        div[data-testid="stDataFrame"],
        div[data-testid="stDataFrame"] > div {{
            background-color: {BG_INPUT} !important;
            border: 1px solid {BORDER_TEAL} !important;
            border-radius: 10px !important;
            overflow: hidden;
            font-size: 15px !important;
        }}
        div[data-testid="stDataFrame"] * {{
            font-size: 15px !important;
        }}

        /* Shared borderless page banners */
        .wp-banner {{
            position: relative;
            width: 100%;
            height: 185px;
            border-radius: 16px;
            overflow: hidden;
            border: none;
            margin-bottom: 0.7rem;
            background-size: cover;
            background-position: center;
            box-shadow: 0 8px 24px rgba(2, 10, 22, 0.40);
        }}
        .wp-banner-home {{
            height: 260px;
            margin-bottom: 0.95rem;
        }}
        .wp-banner-overlay {{
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, rgba(6, 24, 43, 0.70) 0%, rgba(6, 24, 43, 0.38) 54%, rgba(6, 24, 43, 0.10) 100%);
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: flex-start;
            gap: 8px;
            padding: 1.4rem 2.2rem;
        }}
        .wp-banner-title-home {{
            font-size: 64px;
            font-weight: 800;
            color: {TEXT_MAIN};
            line-height: 1.04;
            margin: 0;
            text-shadow: 0 4px 18px rgba(0, 0, 0, 0.70);
        }}
        .wp-banner-sub-home {{
            font-size: 32px;
            font-weight: 700;
            color: {TEXT_MAIN};
            margin: 0;
            line-height: 1.16;
            text-shadow: 0 3px 12px rgba(0, 0, 0, 0.70);
        }}
        .wp-banner-title {{
            font-size: 46px;
            font-weight: 800;
            color: {TEXT_MAIN};
            line-height: 1.10;
            margin: 0;
            text-shadow: 0 3px 14px rgba(0, 0, 0, 0.65);
        }}
        .wp-banner-quote {{
            font-size: 20px;
            font-style: italic;
            font-weight: 600;
            color: {LIME_ACCENT};
            line-height: 1.25;
            margin: 0;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.65);
        }}
        .wp-banner-badge {{
            position: absolute;
            right: 1.25rem;
            bottom: 0.95rem;
            background: rgba(15, 34, 56, 0.90);
            border: 1px solid {BORDER_TEAL};
            border-radius: 9px;
            padding: 0.34rem 0.8rem;
            color: {TEXT_MAIN};
            font-size: 15px;
            font-weight: 600;
        }}

        /* Equal-height KPI card: 15px semi-bold label, 28px bold value */
        .wp-kpi {{
            background: linear-gradient(155deg, {BG_INPUT} 0%, #091E34 100%);
            border: 1px solid {BORDER_TEAL};
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 6px 18px rgba(2, 10, 22, 0.32);
            display: flex;
            align-items: center;
            gap: 0.85rem;
            min-height: 118px;
            height: 100%;
        }}
        .wp-kpi-icon {{
            width: 48px;
            height: 48px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.45rem;
            flex-shrink: 0;
        }}
        .wp-kpi-body {{
            flex: 1;
            min-width: 0;
        }}
        .wp-kpi-label {{
            font-size: 16px;
            color: {TEXT_MAIN};
            font-weight: 700;
            margin-bottom: 3px;
            opacity: 1;
        }}
        .wp-kpi-value {{
            font-size: 28px;
            font-weight: 700;
            color: {TEXT_MAIN};
            line-height: 1.18;
            opacity: 1;
        }}
        .wp-kpi-sub {{
            font-size: 15px;
            font-weight: 600;
            margin-top: 4px;
            opacity: 1;
        }}

        /* Module info card on Home */
        .wp-mod-card {{
            background: linear-gradient(160deg, {BG_INPUT} 0%, #091E34 100%);
            border: 1px solid {BORDER_TEAL};
            border-radius: 14px;
            padding: 1rem 1.05rem;
            min-height: 132px;
            height: 100%;
            box-shadow: 0 6px 16px rgba(2, 10, 22, 0.28);
        }}
        .wp-mod-title {{
            font-size: 20px;
            font-weight: 800;
            color: {TEXT_MAIN};
            margin-bottom: 0.32rem;
        }}
        .wp-mod-tag {{
            display: inline-block;
            background: rgba(32, 201, 151, 0.18);
            border: 1px solid rgba(32, 201, 151, 0.45);
            color: {EMERALD};
            font-size: 15px;
            font-weight: 700;
            border-radius: 6px;
            padding: 0.14rem 0.52rem;
            margin-bottom: 0.38rem;
        }}
        .wp-mod-desc {{
            font-size: 15px;
            color: {TEXT_SECONDARY};
            line-height: 1.4;
            opacity: 1;
        }}

        /* Section and chart titles: slightly bolder & bigger (24px extra bold) */
        .wp-major-heading {{
            font-size: 24px;
            font-weight: 800;
            color: {TEXT_MAIN};
            margin: 0.9rem 0 0.5rem 0;
            opacity: 1;
        }}
        .wp-sec-title {{
            font-size: 24px;
            font-weight: 800;
            color: {TEXT_MAIN};
            margin: 0 0 0.24rem 0;
            line-height: 1.25;
            opacity: 1;
        }}
        .wp-sec-note {{
            font-size: 15px;
            color: {TEXT_SECONDARY};
            margin: 0 0 0.6rem 0;
            opacity: 1;
        }}
        .wp-asof-foot {{
            font-size: 15px;
            color: {TEXT_SECONDARY};
            margin-top: 0.35rem;
            opacity: 1;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_banner(
    title: str,
    subtitle: str = "",
    quote: str = "",
    image_path: Path | None = None,
    right_badge: str = "",
    is_home: bool = False,
) -> None:
    """Shared borderless banner for Home and all 4 module pages."""
    uri = image_to_base64(image_path) if image_path else None
    bg_style = (
        f"background-image:url('{uri}');"
        if uri
        else f"background: linear-gradient(120deg, {BG_CARD} 0%, #0A3142 100%);"
    )
    banner_cls = "wp-banner wp-banner-home" if is_home else "wp-banner"
    title_cls = "wp-banner-title-home" if is_home else "wp-banner-title"

    if is_home and subtitle:
        second_line = f'<div class="wp-banner-sub-home">{subtitle}</div>'
    elif quote:
        second_line = f'<div class="wp-banner-quote">“{quote}”</div>'
    else:
        second_line = ""

    badge_html = f'<div class="wp-banner-badge">{right_badge}</div>' if right_badge else ""
    st.markdown(
        f'<div class="{banner_cls}" style="{bg_style}">'
        f'<div class="wp-banner-overlay">'
        f'<div class="{title_cls}">{title}</div>'
        f'{second_line}'
        f'</div>'
        f'{badge_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(
    icon: str,
    label: str,
    value: str,
    sub_text: str,
    sub_color: str = EMERALD,
    icon_bg: str = "rgba(32, 201, 151, 0.16)",
    accent_color: str = EMERALD,
) -> str:
    return (
        f'<div class="wp-kpi">'
        f'<div class="wp-kpi-icon" style="background:{icon_bg};border:1px solid {accent_color}45;">{icon}</div>'
        f'<div class="wp-kpi-body">'
        f'<div class="wp-kpi-label">{label}</div>'
        f'<div class="wp-kpi-value">{value}</div>'
        f'<div class="wp-kpi-sub" style="color:{sub_color};">{sub_text}</div>'
        f'</div>'
        f'</div>'
    )


def render_section_title(title: str, note: str = "") -> None:
    note_html = f'<div class="wp-sec-note">{note}</div>' if note else ""
    st.markdown(f'<div class="wp-sec-title">{title}</div>{note_html}', unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str = "", right_badge: str = "", icon: str = "🏪") -> None:
    render_page_banner(title=title, right_badge=right_badge)


def apply_plotly_theme(fig: go.Figure, height: int = 300, show_legend: bool = True) -> go.Figure:
    """Apply consistent dark-navy & emerald Plotly styling with crisp #E6F1FF axis labels."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=16, r=28, t=36, b=24),
        font=dict(family="Inter, sans-serif", color=TEXT_SECONDARY, size=14),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=TEXT_MAIN, size=14),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(31, 86, 96, 0.42)",
            zeroline=False,
            linecolor=BORDER_TEAL,
            tickfont=dict(color=TEXT_SECONDARY, size=13),
            title_font=dict(color=TEXT_SECONDARY, size=14),
            automargin=True,
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(31, 86, 96, 0.42)",
            zeroline=False,
            linecolor="rgba(0,0,0,0)",
            tickfont=dict(color=TEXT_SECONDARY, size=13),
            title_font=dict(color=TEXT_SECONDARY, size=14),
            automargin=True,
        ),
        hoverlabel=dict(
            bgcolor=BG_INPUT,
            bordercolor=EMERALD,
            font=dict(color=TEXT_MAIN, family="Inter, sans-serif", size=14),
        ),
    )
    return fig
