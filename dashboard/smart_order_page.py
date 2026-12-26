"""
Smart Order Recommendation page powered by outputs/predictions/smart_order_recommendations.csv
and outputs/reports/smart_order_backtest.csv.

Computes a 7-day forward replenishment plan purely in memory without modifying CSVs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, recall_score

from dashboard.dashboard_styles import (
    BLUE_SECONDARY,
    EMERALD,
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
from dashboard.data_service import ASSETS_DIR, format_inr, format_int


def compute_7day_plan(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate the 7-day replenishment plan strictly in memory."""
    out = df.copy()
    lt = pd.to_numeric(out["supplier_lead_time"], errors="coerce").fillna(0.0)
    ltd = pd.to_numeric(out["lead_time_demand"], errors="coerce").fillna(0.0)
    sp = pd.to_numeric(out["stock_position"], errors="coerce").fillna(0.0)
    rp = pd.to_numeric(out["reorder_point"], errors="coerce").fillna(0.0)

    daily_demand = np.where(lt > 0, ltd / lt, 0.0)
    projected_7d = sp - daily_demand * 7.0
    days_to_reorder = np.where(
        daily_demand > 0,
        np.maximum(0.0, (sp - rp) / np.where(daily_demand > 0, daily_demand, 1.0)),
        np.nan,
    )
    planned_qty = np.where(
        daily_demand > 0,
        np.ceil(np.maximum(0.0, rp - projected_7d)),
        0.0,
    ).astype(int)

    statuses = []
    for dd, pos, rpt, dtr in zip(daily_demand, sp, rp, days_to_reorder):
        if dd <= 0:
            statuses.append("Not needed")
        elif pos <= rpt:
            statuses.append("Today")
        elif dtr <= 3:
            statuses.append("Within 3 days")
        elif dtr <= 7:
            statuses.append("Within 7 days")
        else:
            statuses.append("Not needed")

    out["daily_demand"] = daily_demand
    out["projected_position_7d"] = projected_7d
    out["days_to_reorder_plan"] = days_to_reorder
    out["planned_order_qty"] = planned_qty
    out["plan_status"] = statuses
    return out


def render_smart_order(sales_df: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> None:
    df = tables.get("smart_order", pd.DataFrame()).copy()
    bt = tables.get("smart_backtest", pd.DataFrame()).copy()

    if df.empty:
        render_page_banner(
            title="Smart Order Recommendation",
            quote="Order smart. Waste less.",
            image_path=ASSETS_DIR / "banner_smart_order.jpg",
        )
        st.warning("smart_order_recommendations.csv not found.")
        return

    as_of = fmt_date(df["recommendation_date"].max())
    render_page_banner(
        title="Smart Order Recommendation",
        quote="Order smart. Waste less.",
        image_path=ASSETS_DIR / "banner_smart_order.jpg",
        
    )

    # Global sidebar Store & Product filters + page search
    sel_store = st.session_state.get("global_store", "All Stores")
    sel_prod = st.session_state.get("global_product", "All Products")
    search_q = st.text_input("Search Product / ID", placeholder="e.g. Curd, Milk, PRD014", key="so_search")

    fdf = df.copy()
    if sel_store != "All Stores":
        fdf = fdf[fdf["store_id"] == sel_store]
    if sel_prod != "All Products":
        fdf = fdf[fdf["product_name"] == sel_prod]
    if search_q.strip():
        q = search_q.strip().lower()
        fdf = fdf[
            fdf["product_name"].astype(str).str.lower().str.contains(q, na=False)
            | fdf["product_id"].astype(str).str.lower().str.contains(q, na=False)
        ]

    if fdf.empty:
        st.info("No smart order records match the current store and search filter.")
        return

    plan = compute_7day_plan(fdf)

    # Join unit_cost on (product_id, store_id, date) from retail_cleaned.csv for Reorder Value (₹)
    has_cost = False
    reorder_val = None
    if not sales_df.empty and "unit_cost" in sales_df.columns:
        cost_lkp = sales_df[["product_id", "store_id", "date", "unit_cost"]].drop_duplicates(
            subset=["product_id", "store_id", "date"]
        )
        plan_join = plan.copy()
        plan_join["date"] = pd.to_datetime(plan_join["recommendation_date"], errors="coerce")
        plan_join = plan_join.merge(cost_lkp, on=["product_id", "store_id", "date"], how="left")
        has_cost = plan_join["unit_cost"].notna().any()
        if has_cost:
            reorder_val = float((plan_join["planned_order_qty"] * plan_join["unit_cost"].fillna(0.0)).sum())

    total_stock_pos = float(plan["stock_position"].sum())
    total_pending = float(plan["pending_orders"].sum())
    items_with_pending = int((plan["pending_orders"] > 0).sum())

    # 4 NEW Cards
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        st.markdown(
            render_kpi_card(
                "💰",
                "Reorder Value (7d plan)",
                format_inr(reorder_val) if reorder_val is not None else "N/A",
                f"planned qty × unit_cost · {as_of}" if has_cost else "unit_cost column missing",
                EMERALD,
                "rgba(32,201,151,0.16)",
                EMERALD,
            ),
            unsafe_allow_html=True,
        )
    with n2:
        st.markdown(
            render_kpi_card(
                "🏬",
                "Total Stock Position",
                format_int(total_stock_pos),
                f"stock_position · {as_of}",
                BLUE_SECONDARY,
                "rgba(56,189,248,0.16)",
                BLUE_SECONDARY,
            ),
            unsafe_allow_html=True,
        )
    with n3:
        st.markdown(
            render_kpi_card(
                "🚚",
                "Total Pending Orders",
                format_int(total_pending),
                f"pending_orders · {as_of}",
                ORANGE_WARN,
                "rgba(245,166,35,0.16)",
                ORANGE_WARN,
            ),
            unsafe_allow_html=True,
        )
    with n4:
        st.markdown(
            render_kpi_card(
                "📋",
                "Items with Pending Orders",
                f"{items_with_pending:,}",
                f"pending_orders > 0 · {as_of}",
                EMERALD,
                "rgba(16,185,129,0.16)",
                EMERALD,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Existing 4 KPI cards (7-day plan)
    planned_total = int(plan["planned_order_qty"].sum())
    within_3 = int(plan["plan_status"].isin(["Today", "Within 3 days"]).sum())
    days_4_7 = int((plan["plan_status"] == "Within 7 days").sum())
    not_needed = int((plan["plan_status"] == "Not needed").sum())
    reorder_today_actual = int((fdf["action"] == "REORDER NOW").sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi_card("📦", "Planned Order Qty (7 days)", format_int(planned_total), "Total planned units", EMERALD, "rgba(32,201,151,0.16)", EMERALD), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("🚨", "Within 3 Days (includes Today)", f"{within_3}", f"Today: {int((plan['plan_status']=='Today').sum())} · Days 1–3: {int((plan['plan_status']=='Within 3 days').sum())}", RED_CRIT, "rgba(240,82,82,0.16)", RED_CRIT), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("⏳", "Days 4–7", f"{days_4_7}", "Plan status: Within 7 days", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("✅", "Not Needed", f"{not_needed}", "Above 7-day reorder threshold", BLUE_SECONDARY, "rgba(56,189,248,0.16)", BLUE_SECONDARY), unsafe_allow_html=True)

    st.markdown(
        f'<div style="margin:0.65rem 0 0.75rem 0;font-size:0.94rem;color:{TEXT_MAIN};">'
        f'<b>Reorder today (actual): {reorder_today_actual}</b>'
        f'<span style="color:{TEXT_SECONDARY};margin-left:1rem;font-size:0.86rem;">'
        f'7-day plan, estimated from average lead-time demand. Assumes no new orders are placed.'
        f'</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Top 10 products by planned_order_qty
    with st.container(border=True):
        render_section_title("📊 Top 10 Products by Planned Order Qty (7 days)", f"as of {as_of}")
        top10 = plan.sort_values("planned_order_qty", ascending=False).head(10).copy()
        if top10["planned_order_qty"].sum() > 0:
            labels = top10["product_name"].astype(str) + " (" + top10["store_id"].astype(str) + ")"
            bar_colors = [
                RED_CRIT if s in ("Today", "Within 3 days") else (ORANGE_WARN if s == "Within 7 days" else EMERALD)
                for s in top10["plan_status"]
            ]
            fig = go.Figure(
                go.Bar(
                    x=top10["planned_order_qty"],
                    y=labels,
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{int(v):,}" for v in top10["planned_order_qty"]],
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=12),
                    hovertemplate="<b>%{y}</b><br>Planned Qty: %{x:,.0f}<extra></extra>",
                )
            )
            apply_plotly_theme(fig, height=340, show_legend=False)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(title_text="Planned Order Qty (units)", range=[0, top10["planned_order_qty"].max() * 1.22])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            st.info("All filtered products have 0 planned order quantity over the next 7 days.")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # 7-day Plan Table
    with st.container(border=True):
        render_section_title("📋 7-Day Replenishment Plan", f"as of {as_of} — Calculated in memory (raw values exported in CSV).")
        tbl = plan.sort_values(["planned_order_qty", "days_to_reorder_plan"], ascending=[False, True]).copy()
        tbl["Days to Reorder"] = tbl["days_to_reorder_plan"].round(1)
        tbl["Stock Position"] = tbl["stock_position"].round(1)
        tbl["Reorder Point"] = tbl["reorder_point"].round(1)
        tbl = tbl.rename(
            columns={
                "product_name": "Product",
                "store_id": "Store",
                "plan_status": "Plan Status",
                "planned_order_qty": "Planned Qty",
            }
        )
        show_cols = [
            "Product",
            "Store",
            "Plan Status",
            "Days to Reorder",
            "Planned Qty",
            "Stock Position",
            "Reorder Point",
        ]
        st.dataframe(tbl[show_cols], width="stretch", hide_index=True, height=370)
        st.download_button(
            "⬇️ Download 7-Day Plan (CSV)",
            data=plan[
                [
                    "product_id", "product_name", "store_id", "plan_status",
                    "days_to_reorder_plan", "planned_order_qty", "stock_position",
                    "reorder_point", "daily_demand", "projected_position_7d",
                    "supplier_lead_time", "lead_time_demand", "action",
                ]
            ].to_csv(index=False).encode("utf-8"),
            file_name="smart_order_7day_plan.csv",
            mime="text/csv",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Backtest chart lower on the page
    with st.container(border=True):
        bt_as_of = fmt_date(bt["date"].max()) if not bt.empty else "N/A"
        render_section_title(
            "🧪 Historical Backtest Validation",
            f"as of {bt_as_of} — Note: actual and recommended order qty share the same safety stock & stock position; 99.91% of rows are 0 for both.",
        )
        if not bt.empty:
            y_true = bt["actual_stockout_risk"].astype(int)
            y_pred = bt["recommended_reorder"].astype(int)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1_val = f1_score(y_true, y_pred, zero_division=0)
            o_mae_all = mean_absolute_error(bt["actual_required_order_qty"], bt["recommended_order_qty"])
            nz = bt[(bt["actual_required_order_qty"] > 0) | (bt["recommended_order_qty"] > 0)]
            o_mae_nz = mean_absolute_error(nz["actual_required_order_qty"], nz["recommended_order_qty"]) if len(nz) else 0.0

            mfig = go.Figure(
                go.Bar(
                    x=[prec * 100, rec * 100, f1_val * 100],
                    y=["Precision", "Recall", "F1 Score"],
                    orientation="h",
                    marker_color=[EMERALD, BLUE_SECONDARY, ORANGE_WARN],
                    text=[f"{v:.1f}%" for v in [prec * 100, rec * 100, f1_val * 100]],
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=12),
                )
            )
            apply_plotly_theme(mfig, height=230, show_legend=False)
            mfig.update_yaxes(autorange="reversed", showgrid=False)
            mfig.update_xaxes(range=[0, 118], title_text="Score %")
            st.plotly_chart(mfig, width="stretch", config={"displayModeBar": False})
            st.markdown(
                f'<div style="font-size:0.86rem;color:{TEXT_MAIN};">'
                f'Backtest Rows: <b>{len(bt):,}</b> &nbsp;|&nbsp; MAE (all): <b>{o_mae_all:.4f} u</b> &nbsp;|&nbsp; '
                f'Non-zero rows ({len(nz)}): MAE = <b>{o_mae_nz:.2f} u</b>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.info("smart_order_backtest.csv not available.")
