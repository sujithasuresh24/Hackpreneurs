"""
Home Dashboard page matching the requested order:
1. Image banner ("HackPreneurs" / "Smart Retail Waste Management")
2. KPI cards
3. "How each module works" cards
4. "Business Overview" with interactive charts & Today's Actions
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.dashboard_styles import (
    BLUE_SECONDARY,
    EMERALD,
    GREEN_PRIMARY,
    ORANGE_WARN,
    RED_CRIT,
    TEXT_MAIN,
    TEXT_SECONDARY,
    apply_plotly_theme,
    fmt_date,
    render_kpi_card,
    render_page_banner,
    render_section_title,
)
from dashboard.data_service import ASSETS_DIR, format_inr


def _pct_delta(curr: float, prev: float) -> tuple[float, bool]:
    if prev and np.isfinite(prev) and prev > 0:
        return ((curr - prev) / prev) * 100.0, True
    return 0.0, False


def _build_todays_actions(
    tables: dict[str, pd.DataFrame],
    selected_store: str,
    search_q: str,
) -> tuple[pd.DataFrame, str]:
    order_df = tables.get("smart_order", pd.DataFrame()).copy()
    waste_df = tables.get("waste_current", pd.DataFrame()).copy()
    stock_df = tables.get("stock_risk", pd.DataFrame()).copy()

    if order_df.empty:
        return pd.DataFrame(), "N/A"

    as_of_date = fmt_date(order_df["recommendation_date"].max())
    base = order_df[
        [
            "product_id",
            "product_name",
            "store_id",
            "current_stock",
            "pending_orders",
            "stock_position",
            "reorder_point",
            "recommended_order_qty",
            "action",
        ]
    ].copy()

    if not waste_df.empty:
        base = base.merge(
            waste_df[["product_id", "store_id", "waste_risk", "predicted_future_waste_7_days"]],
            on=["product_id", "store_id"],
            how="left",
        )
    else:
        base["waste_risk"] = None
        base["predicted_future_waste_7_days"] = np.nan

    sr_date_tag = "N/A"
    if not stock_df.empty:
        latest_sr = stock_df["date"].max()
        sr_date_tag = fmt_date(latest_sr)
        sr_latest = stock_df[stock_df["date"] == latest_sr][["product_id", "store_id", "risk_level"]].rename(
            columns={"risk_level": "sr_risk_level"}
        )
        base = base.merge(sr_latest, on=["product_id", "store_id"], how="left")
    else:
        base["sr_risk_level"] = None

    if selected_store != "All Stores":
        base = base[base["store_id"] == selected_store]
    if search_q.strip():
        q = search_q.strip().lower()
        base = base[
            base["product_name"].astype(str).str.lower().str.contains(q, na=False)
            | base["product_id"].astype(str).str.lower().str.contains(q, na=False)
        ]

    rows = []
    for _, r in base.iterrows():
        curr_stock = float(r["current_stock"]) if pd.notna(r["current_stock"]) else 0.0
        pending = float(r["pending_orders"]) if pd.notna(r["pending_orders"]) else 0.0
        rec_qty = float(r["recommended_order_qty"]) if pd.notna(r["recommended_order_qty"]) else 0.0
        w_risk = str(r["waste_risk"]) if pd.notna(r["waste_risk"]) else ""
        sr_risk = str(r["sr_risk_level"]) if pd.notna(r["sr_risk_level"]) else ""
        order_action = str(r["action"]) if pd.notna(r["action"]) else ""
        pred_waste = r["predicted_future_waste_7_days"]

        if curr_stock <= 0 and pending > 0:
            rows.append({
                "Priority": 1,
                "Product": r["product_name"],
                "Store": r["store_id"],
                "Risk": "High",
                "Problem": f"Zero stock (0) with {int(pending):,} pending (order qty = 0)",
                "Suggested Action": "Check / expedite pending order",
                "Current Stock": int(curr_stock),
                "Pending Orders": int(pending),
                "Source Note": f"Inventory as of {as_of_date}",
            })
        elif curr_stock <= 0:
            rows.append({
                "Priority": 1,
                "Product": r["product_name"],
                "Store": r["store_id"],
                "Risk": "High",
                "Problem": "Zero stock and no pending order",
                "Suggested Action": "Place urgent replenishment order",
                "Current Stock": int(curr_stock),
                "Pending Orders": int(pending),
                "Source Note": f"Inventory as of {as_of_date}",
            })
        elif w_risk == "HIGH" and pending > 0:
            w_txt = f"{pred_waste:.0f}" if pd.notna(pred_waste) else "—"
            rows.append({
                "Priority": 2,
                "Product": r["product_name"],
                "Store": r["store_id"],
                "Risk": "High",
                "Problem": f"High waste risk ({w_txt} u/7d) with {int(pending):,} pending",
                "Suggested Action": "Review pending order",
                "Current Stock": int(curr_stock),
                "Pending Orders": int(pending),
                "Source Note": f"Waste forecast as of {as_of_date}",
            })
        elif rec_qty > 0 or order_action == "ORDER SOON":
            rows.append({
                "Priority": 3,
                "Product": r["product_name"],
                "Store": r["store_id"],
                "Risk": "Medium",
                "Problem": f"Stock {int(curr_stock):,} near reorder point ({r['reorder_point']:.0f})",
                "Suggested Action": "Reorder now" if rec_qty > 0 else "Monitor stock closely (order soon)",
                "Current Stock": int(curr_stock),
                "Pending Orders": int(pending),
                "Source Note": f"Order plan as of {as_of_date}",
            })
        elif sr_risk == "High":
            rows.append({
                "Priority": 4,
                "Product": r["product_name"],
                "Store": r["store_id"],
                "Risk": "High",
                "Problem": f"High stockout risk flag (current stock {int(curr_stock):,})",
                "Suggested Action": "Verify shelf stock and demand",
                "Current Stock": int(curr_stock),
                "Pending Orders": int(pending),
                "Source Note": f"Risk as of {sr_date_tag}",
            })

    actions_df = pd.DataFrame(rows)
    if not actions_df.empty:
        actions_df = (
            actions_df.sort_values(["Priority", "Pending Orders"], ascending=[True, False])
            .drop(columns=["Priority"])
            .head(10)
            .reset_index(drop=True)
        )
    return actions_df, as_of_date


def render_home_dashboard(sales_df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    if sales_df.empty:
        st.error("Retail sales dataset not found at data/processed/retail_cleaned.csv.")
        return

    # 1. Image banner (HackPreneurs bold line 1, Smart Retail Waste Management line 2)
    render_page_banner(
        title="HackPreneurs",
        subtitle="Smart Retail Waste Management",
        image_path=ASSETS_DIR / "grocery_hero_banner.jpg",
        is_home=True,
    )

    # Period calculation for KPIs & Overview charts (driven by sidebar Filters)
    end_dt = sales_df["date"].max()
    window_days = st.session_state.get("global_window", 7)
    selected_store = st.session_state.get("global_store", "All Stores")
    selected_product = st.session_state.get("global_product", "All Products")
    filtered = sales_df if selected_store == "All Stores" else sales_df[sales_df["store_id"] == selected_store]
    if selected_product != "All Products":
        filtered = filtered[filtered["product_name"] == selected_product]
    curr_start = end_dt - pd.Timedelta(days=window_days - 1)
    prev_end = curr_start - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=window_days - 1)
    curr_df = filtered[filtered["date"] >= curr_start]
    prev_df = filtered[(filtered["date"] >= prev_start) & (filtered["date"] <= prev_end)]

    total_sales = float(curr_df["sales_value"].sum())
    prev_sales = float(prev_df["sales_value"].sum())
    sales_delta, has_sales_delta = _pct_delta(total_sales, prev_sales)

    total_waste_cost = float(curr_df["waste_value"].sum())  # units * unit_cost
    prev_waste_cost = float(prev_df["waste_value"].sum())
    waste_delta, has_waste_delta = _pct_delta(total_waste_cost, prev_waste_cost)

    waste_rate = (total_waste_cost / total_sales * 100.0) if total_sales > 0 else 0.0
    prev_rate = (prev_waste_cost / prev_sales * 100.0) if prev_sales > 0 else 0.0
    rate_diff = waste_rate - prev_rate

    all_stores_n = int(sales_df["store_id"].nunique())
    active_stores_n = int(curr_df["store_id"].nunique())

    # 2. KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        arrow = "↑" if sales_delta >= 0 else "↓"
        sub = f"{arrow} {abs(sales_delta):.1f}% vs prior {window_days}d" if has_sales_delta else f"Last {window_days} days"
        st.markdown(
            render_kpi_card("🛒", f"Total Sales ({window_days}d, selling price)", format_inr(total_sales), sub, EMERALD if sales_delta >= 0 else RED_CRIT, "rgba(32,201,151,0.16)", EMERALD),
            unsafe_allow_html=True,
        )
    with k2:
        arrow = "↓" if waste_delta <= 0 else "↑"
        sub = f"{arrow} {abs(waste_delta):.1f}% vs prior {window_days}d" if has_waste_delta else f"Last {window_days} days"
        st.markdown(
            render_kpi_card("🗑️", f"Total Waste ({window_days}d, at unit cost)", format_inr(total_waste_cost), sub, EMERALD if waste_delta <= 0 else ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN),
            unsafe_allow_html=True,
        )
    with k3:
        arrow = "↓" if rate_diff <= 0 else "↑"
        st.markdown(
            render_kpi_card("🍃", "Waste Rate (cost / sales)", f"{waste_rate:.1f}%", f"{arrow} {abs(rate_diff):.1f}% pts vs prior {window_days}d", EMERALD if rate_diff <= 0 else RED_CRIT, "rgba(16,185,129,0.18)", GREEN_PRIMARY),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card("🏬", "Stores Active", f"{active_stores_n} / {all_stores_n}", f"{int(curr_df['product_id'].nunique())} SKUs tracked", BLUE_SECONDARY, "rgba(56,189,248,0.16)", BLUE_SECONDARY),
            unsafe_allow_html=True,
        )

    # 3. "How each module works" cards
    st.markdown('<div class="wp-major-heading">How each module works</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    modules_info = [
        (m1, "📈 Demand Forecasting", "XGBoost", "Predicts product-store daily unit demand using lag, rolling, price, promo, and calendar features."),
        (m2, "📦 Stock Risk Identification", "Random Forest + stock cover rules", "Classifies 7-day stockout risk combining ML probability (threshold 0.70) with stock cover vs lead time."),
        (m3, "🛒 Smart Order Recommendation", "Formula based", "Computes reorder point from lead-time demand forecast and safety stock at a 95% service level (z = 1.65)."),
        (m4, "♻️ Wastage Prediction", "XGBoost", "Confirmed from waste_risk_model.pkl: forecasts 7-day future waste units and assigns Low / Medium / High risk."),
    ]
    for col, title, tag, desc in modules_info:
        with col:
            st.markdown(
                f'<div class="wp-mod-card">'
                f'<div class="wp-mod-title">{title}</div>'
                f'<span class="wp-mod-tag">{tag}</span>'
                f'<div class="wp-mod-desc">{desc}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Business Overview (uses sidebar Store, Product, Date range)
    st.markdown('<div class="wp-major-heading">Business Overview</div>', unsafe_allow_html=True)

    search_q = st.text_input("Search Product (Today's Actions)", placeholder="e.g. Curd, Milk, PRD014", key="home_search")
    daily = (
        curr_df.groupby("date", as_index=False)
        .agg(units_sold=("units_sold", "sum"), waste_units=("waste_units", "sum"))
        .sort_values("date")
    )

    r2_l, r2_r = st.columns([1.75, 1.0])
    with r2_l:
        with st.container(border=True):
            render_section_title("📊 Sales vs Waste Trend (Units)", f"Daily totals, {fmt_date(curr_start)} – {fmt_date(end_dt)} (unsmoothed)")
            fig_t = go.Figure()
            fig_t.add_trace(
                go.Scatter(
                    x=daily["date"],
                    y=daily["units_sold"],
                    name="Units Sold",
                    mode="lines+markers",
                    line=dict(color=EMERALD, width=2.5),
                    marker=dict(size=6, color=EMERALD),
                    hovertemplate="%{x|%d %b %Y}<br>Units Sold: <b>%{y:,.0f}</b><extra></extra>",
                )
            )
            fig_t.add_trace(
                go.Scatter(
                    x=daily["date"],
                    y=daily["waste_units"],
                    name="Waste Units",
                    mode="lines+markers",
                    line=dict(color=ORANGE_WARN, width=2.5),
                    marker=dict(size=6, color=ORANGE_WARN),
                    hovertemplate="%{x|%d %b %Y}<br>Waste Units: <b>%{y:,.0f}</b><extra></extra>",
                )
            )
            apply_plotly_theme(fig_t, height=290, show_legend=True)
            fig_t.update_xaxes(tickformat="%d %b")
            fig_t.update_yaxes(title_text="Units")
            st.plotly_chart(fig_t, width="stretch", config={"displayModeBar": False})
            st.markdown(f'<div class="wp-asof-foot">as of {fmt_date(end_dt)}</div>', unsafe_allow_html=True)

    with r2_r:
        with st.container(border=True):
            stock_df = tables.get("stock_risk", pd.DataFrame())
            if not stock_df.empty:
                sdf = stock_df if selected_store == "All Stores" else stock_df[stock_df["store_id"] == selected_store]
                latest_sr = sdf["date"].max()
                render_section_title("⚠️ Stock Risk Overview", "7-day stockout risk distribution")
                counts = sdf[sdf["date"] == latest_sr]["risk_level"].value_counts()
                low_n = int(counts.get("Low", 0))
                med_n = int(counts.get("Medium", 0))
                high_n = int(counts.get("High", 0))
                total_n = max(low_n + med_n + high_n, 1)
                at_risk_pct = round(((med_n + high_n) / total_n) * 100)

                fig_d = go.Figure(
                    data=[
                        go.Pie(
                            labels=["Low", "Medium", "High"],
                            values=[low_n, med_n, high_n],
                            hole=0.66,
                            marker=dict(colors=[EMERALD, ORANGE_WARN, RED_CRIT], line=dict(color="#0D2742", width=2)),
                            textinfo="none",
                            sort=False,
                            hovertemplate="<b>%{label}</b>: %{value} items (%{percent})<extra></extra>",
                        )
                    ]
                )
                fig_d.add_annotation(
                    text=f"<b style='font-size:22px;color:{TEXT_MAIN}'>{at_risk_pct}%</b><br><span style='color:{TEXT_SECONDARY}'>Med + High</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                )
                apply_plotly_theme(fig_d, height=235, show_legend=False)
                fig_d.update_layout(margin=dict(l=8, r=8, t=8, b=8))
                st.plotly_chart(fig_d, width="stretch", config={"displayModeBar": False})
                st.markdown(
                    f'<div style="display:flex;justify-content:space-around;font-size:0.86rem;padding-top:4px;">'
                    f'<span style="color:{EMERALD};font-weight:700;">● Low: {low_n}</span>'
                    f'<span style="color:{ORANGE_WARN};font-weight:700;">● Medium: {med_n}</span>'
                    f'<span style="color:{RED_CRIT};font-weight:700;">● High: {high_n}</span>'
                    f'</div>'
                    f'<div class="wp-asof-foot">as of {fmt_date(latest_sr)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                render_section_title("⚠️ Stock Risk Overview")
                st.info("No stock risk prediction file found.")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Today's Actions (Rule-based suggestion, top 10)
    with st.container(border=True):
        actions_df, action_date = _build_todays_actions(tables, selected_store, search_q)
        render_section_title(
            "🧭 Today's Actions — Top 10 (Rule-based suggestion)",
            f"Current stock & pending orders from {action_date}. Zero-stock items flagged even when order qty = 0.",
        )
        if not actions_df.empty:
            st.dataframe(
                actions_df[["Product", "Store", "Risk", "Problem", "Suggested Action", "Current Stock", "Pending Orders", "Source Note"]],
                width="stretch",
                hide_index=True,
                height=340,
            )
            st.download_button(
                "⬇️ Download Today's Actions (CSV)",
                data=actions_df.to_csv(index=False).encode("utf-8"),
                file_name="todays_actions.csv",
                mime="text/csv",
                key="home_dl_actions",
            )
        else:
            st.info("No action items match the selected store and search filter.")
