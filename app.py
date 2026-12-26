"""
HackPreneurs – Smart Retail Waste Management Dashboard
Entry point with PostgreSQL-backed authentication gate.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="HackPreneurs – Smart Retail Waste Management",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.auth_service import verify_remember_token
from dashboard.dashboard_styles import image_to_base64, inject_dashboard_css
from dashboard.data_service import (
    load_model_metadata,
    load_prediction_tables,
    load_sales_data,
)
from dashboard.demand_forecasting_page import render_demand_forecasting
from dashboard.home_dashboard import render_home_dashboard
from dashboard.login_page import render_login_page
from dashboard.sidebar import render_sidebar
from dashboard.smart_order_page import render_smart_order
from dashboard.stock_risk_page import render_stock_risk
from dashboard.wastage_prediction_page import render_wastage_prediction

BASE_DIR = Path(__file__).resolve().parent
STORE_BG_PATH = BASE_DIR / "assets" / "store_bg.jpg"


def _ensure_authenticated() -> bool:
    if st.session_state.get("user"):
        return True

    token = st.query_params.get("session")
    if token:
        user = verify_remember_token(str(token))
        if user is not None:
            st.session_state["user"] = user
            st.session_state["remember_token"] = str(token)
            return True
        if "session" in st.query_params:
            del st.query_params["session"]
    return False


def main() -> None:
    if not _ensure_authenticated():
        render_login_page()
        return

    sidebar_bg_uri = image_to_base64(STORE_BG_PATH)
    inject_dashboard_css(sidebar_bg_uri=sidebar_bg_uri)

    sales_df, data_source = load_sales_data(prefer_db=True)
    tables = load_prediction_tables()
    model_meta = load_model_metadata()

    active_page = render_sidebar(sales_df=sales_df)

    if active_page == "Home Dashboard":
        render_home_dashboard(sales_df, tables)
    elif active_page == "Demand Forecasting":
        render_demand_forecasting(sales_df, tables, model_meta)
    elif active_page == "Stock Risk Identification":
        render_stock_risk(sales_df, tables, model_meta)
    elif active_page == "Smart Order Recommendation":
        render_smart_order(sales_df, tables)
    elif active_page == "Wastage Prediction":
        render_wastage_prediction(sales_df, tables, model_meta)
    else:
        render_home_dashboard(sales_df, tables)


if __name__ == "__main__":
    main()
