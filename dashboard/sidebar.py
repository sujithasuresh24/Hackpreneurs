"""
HackPreneurs left sidebar matching the reference image:
- Top: 🍃 logo in green-bordered rounded box, "HackPreneurs" + 16px gap,
  "Smart Retail Waste Management" (bold 17px) + 28px gap
- 5 menu buttons: bold 18px text, 64px height, 16px gap, #0C2638 dark card for all 5,
  green line icons on left, ">" arrow on right
- Filters box below menu: Store, Product, Date range (connected to all pages)
- 40px gap before Logout button at the end
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.auth_service import revoke_remember_token
from dashboard.dashboard_styles import (
    ACCENT_BORDER,
    BG_CARD,
    LIME_ACCENT,
    TEXT_MAIN,
)

NAV_ITEMS = [
    ("Home Dashboard", "Home Dashboard"),
    ("Demand Forecasting", "Demand Forecasting"),
    ("Stock Risk Identification", "Stock Risk Identification"),
    ("Smart Order Recommendation", "Smart Order Recommendation"),
    ("Wastage Prediction", "Wastage Prediction"),
]


def render_sidebar(sales_df: pd.DataFrame | None = None) -> str:
    """Render the HackPreneurs sidebar and return the active page key."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Home Dashboard"

    with st.sidebar:
        st.markdown(
            f'<div style="text-align:center;margin:0;padding:0;">'
            f'<div style="width:52px;height:52px;border-radius:14px;background:{BG_CARD};'
            f'border:2px solid {ACCENT_BORDER};display:flex;align-items:center;justify-content:center;'
            f'font-size:26px;margin:0 auto;box-shadow:0 0 14px rgba(57,226,122,0.28);">🍃</div>'
            f'<div style="margin-top:10px;margin-bottom:16px;font-size:32px;font-weight:800;line-height:1.08;letter-spacing:-0.015em;">'
            f'<span style="color:{TEXT_MAIN};">Hack</span>'
            f'<span style="color:{LIME_ACCENT};">Preneurs</span>'
            f'</div>'
            f'<div style="margin:0 0 28px 0;font-size:17px;font-weight:700;color:{TEXT_MAIN};line-height:1.2;">'
            f'Smart Retail Waste Management</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        active = st.session_state["active_page"]
        for page_key, label in NAV_ITEMS:
            is_active = page_key == active
            if st.button(
                label,
                key=f"nav_{page_key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["active_page"] = page_key
                st.rerun()

        # Filters box below the menu (Store, Product, Date range)
        stores = ["All Stores"]
        products = ["All Products"]
        if sales_df is not None and not sales_df.empty:
            if "store_id" in sales_df.columns:
                stores += sorted(sales_df["store_id"].dropna().unique().tolist())
            if "product_name" in sales_df.columns:
                products += sorted(sales_df["product_name"].dropna().unique().tolist())

        with st.container(border=True):
            st.markdown(
                f'<div style="font-size:17px;font-weight:800;color:{LIME_ACCENT};margin-bottom:8px;">Filters</div>',
                unsafe_allow_html=True,
            )
            st.selectbox("Store", stores, key="global_store")
            st.selectbox("Product", products, key="global_product")
            st.selectbox(
                "Date range",
                [7, 14, 30],
                format_func=lambda d: f"Last {d} Days",
                key="global_window",
            )

        # Logout button (no username, closer to Filters box)
        if st.button(
            "Logout",
            key="btn_logout",
            type="secondary",
            width="stretch",
        ):
            token = st.session_state.pop("remember_token", None) or st.query_params.get("session")
            if token:
                revoke_remember_token(str(token))
            if "session" in st.query_params:
                del st.query_params["session"]
            st.session_state.pop("user", None)
            st.session_state["active_page"] = "Home Dashboard"
            st.rerun()

    return st.session_state["active_page"]
