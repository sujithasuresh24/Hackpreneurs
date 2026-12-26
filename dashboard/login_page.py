"""
Login, Sign Up, and Forgot Password (OTP) page for HackPreneurs.
Uses a clean two-column Streamlit layout (55% left branding, 45% right login card)
with proportional scaling (--u: min(100vw/1811, 100vh/868)) and zero overlapping elements.
All HTML/CSS blocks are flattened via render() so Streamlit never shows raw HTML.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.auth_service import (
    authenticate_user,
    create_remember_token,
    register_user,
    request_password_reset,
    reset_password_with_otp,
)
from dashboard.dashboard_styles import (
    ACCENT_BORDER,
    BG_MAIN,
    BORDER_TEAL,
    GREEN_PRIMARY,
    LIME_ACCENT,
    TEXT_MAIN,
    TEXT_SECONDARY,
    image_to_base64,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STORE_BG_PATH = BASE_DIR / "assets" / "store_bg.jpg"


def render(html: str) -> None:
    """Flatten indented multi-line HTML/CSS so Streamlit never treats it as a code block."""
    flat = " ".join(line.strip() for line in html.splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


def _inject_login_css(bg_uri: str | None) -> None:
    bg_css = (
        f"background-image: linear-gradient(90deg, rgba(7, 26, 43, 0.78) 0%, "
        f"rgba(7, 26, 43, 0.68) 50%, rgba(7, 26, 43, 0.84) 100%), "
        f"url('{bg_uri}') !important; "
        f"background-size: cover !important; "
        f"background-position: center !important; "
        f"background-repeat: no-repeat !important; "
        f"background-attachment: fixed !important;"
        if bg_uri
        else f"background: {BG_MAIN} !important;"
    )

    render(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:ital,wght@0,400;0,600;0,700;0,800;1,700&display=swap');

        :root {{
            --u: min(calc(100vw / 1811), calc(100vh / 868));
        }}

        html, body, [class*="css"] {{
            font-family: 'Source Sans 3', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
            color: {TEXT_MAIN};
        }}

        html, body {{
            margin: 0 !important;
            padding: 0 !important;
            overflow-x: hidden !important;
        }}

        .stApp {{
            {bg_css}
            min-height: 100vh !important;
            width: 100% !important;
            overflow-x: hidden !important;
        }}

        header[data-testid="stHeader"],
        footer,
        div[data-testid="stToolbar"] {{
            display: none !important;
        }}

        section[data-testid="stSidebar"] {{
            display: none !important;
        }}

        section[data-testid="stMain"],
        section[data-testid="stMain"] > div:first-child {{
            padding: 0 !important;
            margin: 0 !important;
            min-height: 100vh !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
        }}

        .block-container {{
            width: 100% !important;
            max-width: calc(1760 * var(--u)) !important;
            padding: calc(20 * var(--u)) calc(44 * var(--u)) !important;
            margin: 0 auto !important;
        }}

        /* Top bar (single clean flex row above columns) */
        .wp-top-strip {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            width: 100%;
            margin-bottom: calc(18 * var(--u));
        }}
        .wp-top-left {{
            display: flex;
            align-items: center;
            gap: calc(18 * var(--u));
        }}
        .wp-top-divider {{
            width: calc(2 * var(--u));
            height: calc(52 * var(--u));
            background: rgba(57, 226, 122, 0.55);
        }}
        .wp-top-brand {{
            font-size: calc(30 * var(--u));
            font-weight: 800;
            letter-spacing: 0.01em;
            line-height: 1;
        }}
        .wp-top-pill {{
            display: inline-flex;
            align-items: center;
            gap: calc(10 * var(--u));
            padding: calc(10 * var(--u)) calc(22 * var(--u));
            border-radius: 999px;
            background: rgba(12, 38, 56, 0.85);
            border: calc(1.5 * var(--u)) solid rgba(57, 226, 122, 0.55);
            font-size: calc(17 * var(--u));
            font-weight: 700;
            color: {TEXT_MAIN};
            white-space: nowrap;
        }}
        .wp-top-dot {{
            width: calc(9 * var(--u));
            height: calc(9 * var(--u));
            border-radius: 50%;
            background: {LIME_ACCENT};
            box-shadow: 0 0 calc(8 * var(--u)) {LIME_ACCENT};
        }}

        /* Vertically center the two columns */
        div[data-testid="stHorizontalBlock"] {{
            align-items: center !important;
        }}

        /* Left column branding flow (NO absolute/fixed positioning) */
        .wp-brand-flow {{
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            width: 100%;
            padding: calc(8 * var(--u)) calc(18 * var(--u));
        }}
        .wp-brand-title {{
            font-size: clamp(36px, calc(76 * var(--u)), 82px);
            font-weight: 800;
            line-height: 1.05;
            letter-spacing: -0.02em;
            margin-top: calc(10 * var(--u));
            white-space: nowrap;
            text-shadow: 0 calc(4 * var(--u)) calc(18 * var(--u)) rgba(0, 0, 0, 0.68);
        }}
        .wp-brand-tagline {{
            font-size: clamp(18px, calc(38 * var(--u)), 42px);
            font-weight: 700;
            font-style: italic;
            color: {TEXT_MAIN};
            line-height: 1.2;
            margin-top: calc(10 * var(--u));
            text-shadow: 0 calc(3 * var(--u)) calc(12 * var(--u)) rgba(0, 0, 0, 0.68);
        }}
        .wp-feature-row {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: calc(18 * var(--u));
            width: 100%;
            max-width: calc(800 * var(--u));
            margin-top: calc(30 * var(--u));
        }}
        .wp-feat-card {{
            background: rgba(12, 38, 56, 0.84);
            border: calc(1.5 * var(--u)) solid rgba(57, 226, 122, 0.45);
            border-radius: calc(18 * var(--u));
            padding: calc(20 * var(--u)) calc(14 * var(--u));
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            backdrop-filter: blur(8px);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }}
        .wp-feat-card:hover {{
            transform: translateY(-3px);
            border-color: {ACCENT_BORDER};
            box-shadow: 0 8px 20px rgba(16, 217, 119, 0.20);
        }}
        .wp-feat-title {{
            font-size: clamp(15px, calc(22 * var(--u)), 24px);
            font-weight: 700;
            color: {TEXT_MAIN};
            margin-top: calc(10 * var(--u));
            line-height: 1.2;
        }}
        .wp-feat-sub {{
            font-size: clamp(12px, calc(17 * var(--u)), 18px);
            color: {TEXT_SECONDARY};
            margin-top: calc(4 * var(--u));
            line-height: 1.25;
        }}
        .wp-bottom-pill {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: calc(10 * var(--u));
            margin-top: calc(28 * var(--u));
            padding: calc(12 * var(--u)) calc(28 * var(--u));
            border-radius: 999px;
            background: rgba(12, 38, 56, 0.86);
            border: calc(1.5 * var(--u)) solid rgba(57, 226, 122, 0.48);
            font-size: clamp(13px, calc(19 * var(--u)), 20px);
            font-weight: 700;
            font-style: italic;
            color: {TEXT_MAIN};
            max-width: 100%;
        }}

        /* Right login card: target BOTH .st-key-login_card and border wrapper cleanly */
        .st-key-login_card,
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background: rgba(12, 38, 56, 0.90) !important;
            border: calc(2 * var(--u)) solid {ACCENT_BORDER} !important;
            border-radius: calc(28 * var(--u)) !important;
            padding: calc(34 * var(--u)) calc(36 * var(--u)) calc(26 * var(--u)) calc(36 * var(--u)) !important;
            width: 100% !important;
            max-width: calc(640 * var(--u)) !important;
            margin: 0 auto !important;
            box-shadow: 0 calc(18 * var(--u)) calc(48 * var(--u)) rgba(2, 10, 22, 0.65), 0 0 calc(28 * var(--u)) rgba(57, 226, 122, 0.24) !important;
            backdrop-filter: blur(12px);
            box-sizing: border-box !important;
        }}
        .st-key-login_card div[data-testid="stVerticalBlock"] {{
            gap: calc(12 * var(--u)) !important;
        }}

        .wp-card-head {{
            font-size: clamp(28px, calc(46 * var(--u)), 48px);
            font-weight: 800;
            color: {TEXT_MAIN};
            text-align: center;
            line-height: 1.1;
            margin: 0;
        }}
        .wp-card-sub {{
            font-size: clamp(16px, calc(24 * var(--u)), 26px);
            font-weight: 400;
            color: {TEXT_SECONDARY};
            text-align: center;
            line-height: 1.25;
            margin-top: calc(4 * var(--u));
        }}
        .wp-card-bar {{
            width: calc(90 * var(--u));
            height: calc(5 * var(--u));
            border-radius: 999px;
            background: linear-gradient(90deg, {GREEN_PRIMARY}, {LIME_ACCENT});
            margin: calc(10 * var(--u)) auto calc(14 * var(--u)) auto;
            box-shadow: 0 0 calc(10 * var(--u)) rgba(57, 226, 122, 0.55);
        }}

        /* Ensure ALL inputs & buttons stay 100% inside the card (never full viewport) */
        .st-key-login_card div[data-testid="stTextInput"],
        .st-key-login_card div.stButton,
        .st-key-login_card div[data-testid="stCheckbox"] {{
            width: 100% !important;
            max-width: 100% !important;
            margin-left: 0 !important;
            margin-right: 0 !important;
        }}

        .st-key-login_card div[data-baseweb="input"] > div {{
            background-color: rgba(7, 26, 43, 0.88) !important;
            border: calc(1.5 * var(--u)) solid {BORDER_TEAL} !important;
            border-radius: calc(12 * var(--u)) !important;
            height: calc(60 * var(--u)) !important;
            min-height: 48px !important;
            padding-left: calc(16 * var(--u)) !important;
            padding-right: calc(12 * var(--u)) !important;
            display: flex !important;
            align-items: center !important;
            width: 100% !important;
        }}
        .st-key-login_card div[data-baseweb="input"] > div:focus-within {{
            border-color: {ACCENT_BORDER} !important;
            box-shadow: 0 0 0 calc(2 * var(--u)) rgba(57, 226, 122, 0.25) !important;
        }}
        .st-key-login_card div[data-baseweb="input"] input {{
            background: transparent !important;
            color: {TEXT_MAIN} !important;
            font-size: clamp(15px, calc(20 * var(--u)), 22px) !important;
        }}
        .st-key-login_card div[data-baseweb="input"] input::placeholder {{
            color: #9FB5C7 !important;
            font-size: clamp(15px, calc(20 * var(--u)), 21px) !important;
        }}

        /* Mail & Lock Lucide icons */
        .st-key-login_card div[data-baseweb="input"]:has(input[type="text"])::before {{
            content: "";
            width: 20px;
            height: 20px;
            flex-shrink: 0;
            margin-right: 12px;
            background-color: {TEXT_SECONDARY};
            -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='20' height='16' x='2' y='4' rx='2'/%3E%3Cpath d='m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7'/%3E%3C/svg%3E") center/contain no-repeat;
            mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='20' height='16' x='2' y='4' rx='2'/%3E%3Cpath d='m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7'/%3E%3C/svg%3E") center/contain no-repeat;
        }}
        .st-key-login_card div[data-baseweb="input"]:has(input[type="password"])::before {{
            content: "";
            width: 20px;
            height: 20px;
            flex-shrink: 0;
            margin-right: 12px;
            background-color: {TEXT_SECONDARY};
            -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='18' height='11' x='3' y='11' rx='2' ry='2'/%3E%3Cpath d='M7 11V7a5 5 0 0 1 10 0v4'/%3E%3C/svg%3E") center/contain no-repeat;
            mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='18' height='11' x='3' y='11' rx='2' ry='2'/%3E%3Cpath d='M7 11V7a5 5 0 0 1 10 0v4'/%3E%3C/svg%3E") center/contain no-repeat;
        }}
        input[type="password"]::-ms-reveal,
        input[type="password"]::-ms-clear {{
            display: none !important;
        }}
        .st-key-login_card button[aria-label*="password"],
        .st-key-login_card div[data-baseweb="input"] button {{
            color: {TEXT_SECONDARY} !important;
            background: transparent !important;
        }}

        /* Remember me + Forgot Password aligned on one row */
        .st-key-login_card div[data-testid="stCheckbox"] label p {{
            font-size: clamp(14px, calc(19 * var(--u)), 20px) !important;
            color: {TEXT_MAIN} !important;
            font-weight: 500 !important;
        }}
        .st-key-btn_goto_forgot button {{
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            height: auto !important;
            min-height: 28px !important;
            padding: 2px 0 !important;
            justify-content: flex-end !important;
        }}
        .st-key-btn_goto_forgot button p {{
            font-size: clamp(14px, calc(19 * var(--u)), 20px) !important;
            color: {LIME_ACCENT} !important;
            font-weight: 600 !important;
            text-align: right !important;
            margin: 0 !important;
        }}
        .st-key-btn_goto_forgot button:hover p {{
            text-decoration: underline !important;
        }}

        /* Primary Sign In button */
        .st-key-login_card div.stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, {GREEN_PRIMARY} 0%, {LIME_ACCENT} 100%) !important;
            color: #041A10 !important;
            border: none !important;
            border-radius: 999px !important;
            height: calc(68 * var(--u)) !important;
            min-height: 52px !important;
            box-shadow: 0 6px 22px rgba(16, 217, 119, 0.36) !important;
            transition: filter 0.16s ease, transform 0.16s ease !important;
        }}
        .st-key-login_card div.stButton > button[kind="primary"] p {{
            color: #041A10 !important;
            font-size: clamp(19px, calc(28 * var(--u)), 32px) !important;
            font-weight: 800 !important;
            margin: 0 !important;
        }}
        .st-key-login_card div.stButton > button[kind="primary"]:hover {{
            filter: brightness(1.06);
            transform: translateY(-1px);
        }}

        /* or divider */
        .wp-or-line {{
            display: flex;
            align-items: center;
            gap: 14px;
            color: {TEXT_MAIN};
            font-size: clamp(14px, calc(19 * var(--u)), 20px);
            font-weight: 700;
            margin: calc(4 * var(--u)) 0;
        }}
        .wp-or-line::before,
        .wp-or-line::after {{
            content: "";
            flex: 1;
            height: 1px;
            background: rgba(255, 255, 255, 0.24);
        }}

        /* Outlined Create Account / Back button */
        .st-key-login_card div.stButton > button[kind="secondary"]:not(.st-key-btn_goto_forgot button) {{
            background: rgba(7, 26, 43, 0.58) !important;
            border: calc(2 * var(--u)) solid {ACCENT_BORDER} !important;
            border-radius: 999px !important;
            height: calc(60 * var(--u)) !important;
            min-height: 48px !important;
        }}
        .st-key-login_card div.stButton > button[kind="secondary"]:not(.st-key-btn_goto_forgot button) p {{
            color: {LIME_ACCENT} !important;
            font-size: clamp(17px, calc(24 * var(--u)), 26px) !important;
            font-weight: 700 !important;
            margin: 0 !important;
        }}
        .st-key-login_card div.stButton > button[kind="secondary"]:not(.st-key-btn_goto_forgot button):hover {{
            background: rgba(16, 217, 119, 0.14) !important;
        }}

        .wp-card-copy {{
            text-align: center;
            color: {TEXT_SECONDARY};
            font-size: clamp(12px, calc(17 * var(--u)), 18px);
            font-weight: 700;
            margin-top: calc(10 * var(--u));
            letter-spacing: 0.04em;
        }}

        /* Responsive stacking on narrow / mobile screens */
        @media (max-width: 960px) {{
            .wp-feature-row {{
                grid-template-columns: 1fr;
            }}
            .wp-brand-title {{
                white-space: normal;
            }}
        }}
        </style>
        """
    )


def _top_strip_html() -> str:
    return f"""
    <div class="wp-top-strip">
        <div class="wp-top-left">
            <svg viewBox="0 0 24 24" fill="none" stroke="{LIME_ACCENT}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="width:calc(54 * var(--u));height:calc(54 * var(--u));min-width:34px;min-height:34px;filter:drop-shadow(0 0 10px rgba(95,224,74,0.45));">
                <path d="M7 19H4.815a1.83 1.83 0 0 1-1.57-.881 1.785 1.785 0 0 1-.004-1.784L7.196 9.5"/>
                <path d="M11 19h8.203a1.83 1.83 0 0 0 1.556-.89 1.784 1.784 0 0 0 0-1.775l-1.226-2.12"/>
                <path d="m14 16-3 3 3 3"/>
                <path d="M8.293 13.596 7.196 9.5 3.1 10.598"/>
                <path d="m9.344 5.811 1.093-1.892A1.83 1.83 0 0 1 11.985 3a1.784 1.784 0 0 1 1.546.888l3.943 6.843"/>
                <path d="m13.378 9.633 4.096 1.098 1.097-4.096"/>
            </svg>
            <div class="wp-top-divider"></div>
            <div class="wp-top-brand">
                <span style="color:{TEXT_MAIN};">HACK</span><span style="color:{LIME_ACCENT};">PRENEURS</span>
            </div>
        </div>
        <div class="wp-top-pill">
            <svg viewBox="0 0 24 24" fill="none" stroke="{LIME_ACCENT}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="width:calc(20 * var(--u));height:calc(20 * var(--u));min-width:16px;min-height:16px;">
                <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>
                <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>
            </svg>
            <span>Sustainable Tomorrow</span>
            <span class="wp-top-dot"></span>
        </div>
    </div>
    """


def _left_branding_html() -> str:
    return f"""
    <div class="wp-brand-flow">
        <svg viewBox="0 0 128 106" fill="none" style="width:calc(182 * var(--u));height:calc(152 * var(--u));min-width:110px;min-height:92px;">
            <path d="M58 40C58 20 75 8 98 6C96 28 82 42 58 40Z" fill="{LIME_ACCENT}"/>
            <path d="M62 36C72 26 83 18 95 10" stroke="{BG_MAIN}" stroke-width="2.5" stroke-linecap="round"/>
            <path d="M18 22H32L43 68H94L104 34H37" stroke="#FFFFFF" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M46 46H96M49 57H91M58 34V68M76 34V68" stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" opacity="0.9"/>
            <circle cx="48" cy="84" r="7" fill="#FFFFFF"/>
            <circle cx="88" cy="84" r="7" fill="#FFFFFF"/>
        </svg>
        <div class="wp-brand-title">
            <span style="color:#FFFFFF;">HACK</span><span style="color:{LIME_ACCENT};">PRENEURS</span>
        </div>
        <div class="wp-brand-tagline">
            Smart Retail, <span style="color:{LIME_ACCENT};">Smarter</span> Future.
        </div>
        <svg viewBox="0 0 398 22" fill="none" style="width:calc(398 * var(--u));height:calc(22 * var(--u));max-width:80%;margin-top:calc(6 * var(--u));">
            <path d="M4 16C120 4 278 4 394 14" stroke="{LIME_ACCENT}" stroke-width="5" stroke-linecap="round"/>
        </svg>
        <div class="wp-feature-row">
            <div class="wp-feat-card">
                <svg viewBox="0 0 24 24" fill="none" stroke="{LIME_ACCENT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width:calc(48 * var(--u));height:calc(48 * var(--u));min-width:30px;min-height:30px;">
                    <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
                    <path d="m9 12 2 2 4-4"/>
                </svg>
                <div class="wp-feat-title">Secure Access</div>
                <div class="wp-feat-sub">Your data, our priority</div>
            </div>
            <div class="wp-feat-card">
                <svg viewBox="0 0 24 24" fill="none" stroke="{LIME_ACCENT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width:calc(48 * var(--u));height:calc(48 * var(--u));min-width:30px;min-height:30px;">
                    <path d="M3 3v18h18"/>
                    <path d="m19 9-5 5-4-4-3 3"/>
                </svg>
                <div class="wp-feat-title">Better Insights</div>
                <div class="wp-feat-sub">Smarter decisions</div>
            </div>
            <div class="wp-feat-card">
                <svg viewBox="0 0 24 24" fill="none" stroke="{LIME_ACCENT}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="width:calc(48 * var(--u));height:calc(48 * var(--u));min-width:30px;min-height:30px;">
                    <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>
                    <circle cx="9" cy="7" r="4"/>
                    <path d="M22 21v-2a4 4 0 0 0-3-3.87"/>
                    <path d="M16 3.13a4 4 0 0 1 0 7.75"/>
                </svg>
                <div class="wp-feat-title">Grow Together</div>
                <div class="wp-feat-sub">A stronger community</div>
            </div>
        </div>
        <div class="wp-bottom-pill">
            <svg viewBox="0 0 24 24" fill="none" stroke="{LIME_ACCENT}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="width:calc(20 * var(--u));height:calc(20 * var(--u));min-width:16px;min-height:16px;">
                <path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/>
                <path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>
            </svg>
            <span>Building a Sustainable &amp; Smarter Retail Ecosystem →</span>
        </div>
    </div>
    """


def render_login_page() -> None:
    """Render the two-column Sign In / Create Account / Forgot Password page."""
    bg_uri = image_to_base64(STORE_BG_PATH)
    _inject_login_css(bg_uri)

    if "auth_view" not in st.session_state:
        st.session_state["auth_view"] = "signin"

    render(_top_strip_html())

    col_left, col_right = st.columns([1.22, 0.98], gap="large")

    with col_left:
        render(_left_branding_html())

    with col_right:
        with st.container(border=True, key="login_card"):
            view = st.session_state["auth_view"]

            if view == "signin":
                render(
                    '<div class="wp-card-head">Welcome Back!</div>'
                    '<div class="wp-card-sub">Sign in to continue</div>'
                    '<div class="wp-card-bar"></div>'
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="Email Address",
                    label_visibility="collapsed",
                    key="login_email",
                )
                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Password",
                    label_visibility="collapsed",
                    key="login_password",
                )

                c_rem, c_forgot = st.columns([1.0, 1.0])
                with c_rem:
                    remember = st.checkbox("Remember me", key="login_remember")
                with c_forgot:
                    if st.button("Forgot Password?", key="btn_goto_forgot", type="secondary", width="stretch"):
                        st.session_state["auth_view"] = "forgot"
                        st.rerun()

                if st.button("Sign In  →", key="btn_signin", type="primary", width="stretch"):
                    ok, user, msg = authenticate_user(email, password)
                    if ok and user is not None:
                        st.session_state["user"] = user
                        if remember:
                            token = create_remember_token(user["id"])
                            st.session_state["remember_token"] = token
                            st.query_params["session"] = token
                        else:
                            st.session_state.pop("remember_token", None)
                            if "session" in st.query_params:
                                del st.query_params["session"]
                        st.rerun()
                    else:
                        st.error(msg)

                render('<div class="wp-or-line">or</div>')

                if st.button("Create Account", key="btn_goto_signup", type="secondary", width="stretch"):
                    st.session_state["auth_view"] = "signup"
                    st.rerun()

            elif view == "signup":
                render(
                    '<div class="wp-card-head">Create Account</div>'
                    '<div class="wp-card-sub">Register to continue</div>'
                    '<div class="wp-card-bar"></div>'
                )

                name = st.text_input("Full Name", placeholder="Full Name", label_visibility="collapsed", key="reg_name")
                email = st.text_input("Email Address", placeholder="Email Address", label_visibility="collapsed", key="reg_email")
                password = st.text_input("Password", type="password", placeholder="Password (min 8 chars, letters & numbers)", label_visibility="collapsed", key="reg_pw")
                confirm = st.text_input("Confirm Password", type="password", placeholder="Confirm Password", label_visibility="collapsed", key="reg_pw2")

                if st.button("Create Account  →", key="btn_register", type="primary", width="stretch"):
                    ok, msg = register_user(name, email, password, confirm)
                    if ok:
                        st.success(msg)
                        st.session_state["auth_view"] = "signin"
                    else:
                        st.error(msg)

                render('<div class="wp-or-line">or</div>')

                if st.button("←  Back to Sign In", key="btn_back_signin_from_reg", type="secondary", width="stretch"):
                    st.session_state["auth_view"] = "signin"
                    st.rerun()

            else:
                render(
                    '<div class="wp-card-head">Reset Password</div>'
                    '<div class="wp-card-sub">Verify your email with an OTP</div>'
                    '<div class="wp-card-bar"></div>'
                )

                reset_email = st.text_input(
                    "Registered Email",
                    value=st.session_state.get("reset_email", ""),
                    placeholder="Registered Email Address",
                    label_visibility="collapsed",
                    key="fp_email",
                )

                if st.button("Send OTP", key="btn_send_otp", type="primary", width="stretch"):
                    ok, msg = request_password_reset(reset_email)
                    if ok:
                        st.session_state["reset_email"] = reset_email.strip().lower()
                        st.session_state["otp_sent"] = True
                        st.success(msg)
                    else:
                        st.error(msg)

                if st.session_state.get("otp_sent"):
                    otp_code = st.text_input("6-Digit OTP", placeholder="6-Digit OTP", label_visibility="collapsed", key="fp_otp")
                    new_pw = st.text_input("New Password", type="password", placeholder="New Password", label_visibility="collapsed", key="fp_new_pw")
                    confirm_pw = st.text_input("Confirm New Password", type="password", placeholder="Confirm New Password", label_visibility="collapsed", key="fp_confirm_pw")
                    if st.button("Reset Password  →", key="btn_reset_pw", type="primary", width="stretch"):
                        ok, msg = reset_password_with_otp(reset_email, otp_code, new_pw, confirm_pw)
                        if ok:
                            st.success(msg)
                            st.session_state["otp_sent"] = False
                            st.session_state["auth_view"] = "signin"
                        else:
                            st.error(msg)

                render('<div class="wp-or-line">or</div>')

                if st.button("←  Back to Sign In", key="btn_back_signin_from_fp", type="secondary", width="stretch"):
                    st.session_state["otp_sent"] = False
                    st.session_state["auth_view"] = "signin"
                    st.rerun()

            render('<div class="wp-card-copy">© 2026 HackPreneurs</div>')
