"""
Wastage Prediction page powered by models/waste_risk_model.pkl,
outputs/predictions/current_waste_risk_predictions.csv, waste_test_predictions.csv,
waste_model_comparison.csv, and unit_cost joined from retail_cleaned.csv.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.dashboard_styles import (
    BLUE_SECONDARY,
    EMERALD,
    ORANGE_WARN,
    RED_CRIT,
    TEXT_MAIN,
    apply_plotly_theme,
    fmt_date,
    render_kpi_card,
    render_page_banner,
    render_section_title,
)
from dashboard.data_service import ASSETS_DIR, format_inr, format_int


def render_wastage_prediction(
    sales_df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    model_meta: dict[str, dict[str, Any]],
) -> None:
    curr_df = tables.get("waste_current", pd.DataFrame()).copy()
    test_df = tables.get("waste_test", pd.DataFrame()).copy()
    comp_df = tables.get("waste_comp", pd.DataFrame()).copy()

    if curr_df.empty:
        render_page_banner(
            title="Wastage Prediction",
            quote="Every unit saved counts.",
            image_path=ASSETS_DIR / "banner_wastage.jpg",
        )
        st.warning("current_waste_risk_predictions.csv not found.")
        return

    as_of = fmt_date(curr_df["date"].max())
    render_page_banner(
        title="Wastage Prediction",
        quote="Every unit saved counts.",
        image_path=ASSETS_DIR / "banner_wastage.jpg",
        
    )

    # Join unit_cost on (product_id, store_id, date) from retail_cleaned.csv
    has_cost = False
    if not sales_df.empty and "unit_cost" in sales_df.columns:
        cost_lkp = sales_df[["product_id", "store_id", "date", "unit_cost"]].drop_duplicates(
            subset=["product_id", "store_id", "date"]
        )
        curr_df = curr_df.merge(cost_lkp, on=["product_id", "store_id", "date"], how="left")
        curr_df["estimated_cost_loss"] = curr_df["predicted_future_waste_7_days"] * curr_df["unit_cost"]
        has_cost = curr_df["unit_cost"].notna().any()

    sel_store = st.session_state.get("global_store", "All Stores")
    sel_prod = st.session_state.get("global_product", "All Products")
    f1, f2, f3 = st.columns([1.1, 1.1, 1.3])
    with f1:
        cats = ["All Categories"] + sorted(curr_df["category"].dropna().unique().tolist())
        sel_cat = st.selectbox("Category", cats, key="wp_cat")
    with f2:
        sel_risk = st.multiselect("Risk Tier", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"], key="wp_risk")
    with f3:
        search_q = st.text_input("Search Product / ID", placeholder="e.g. Cookies, PRD012", key="wp_search")

    fdf = curr_df.copy()
    if sel_store != "All Stores":
        fdf = fdf[fdf["store_id"] == sel_store]
    if sel_prod != "All Products":
        fdf = fdf[fdf["product_name"] == sel_prod]
    if sel_cat != "All Categories":
        fdf = fdf[fdf["category"] == sel_cat]
    if sel_risk:
        fdf = fdf[fdf["waste_risk"].isin(sel_risk)]
    if search_q.strip():
        q = search_q.strip().lower()
        fdf = fdf[
            fdf["product_name"].astype(str).str.lower().str.contains(q, na=False)
            | fdf["product_id"].astype(str).str.lower().str.contains(q, na=False)
        ]

    # 4 NEW Cards: Current Waste Units, High Waste Risk, Medium Waste Risk, Low Waste Risk
    curr_waste_units = float(fdf["waste_units"].sum()) if not fdf.empty else 0.0
    high_cnt = int((fdf["waste_risk"] == "HIGH").sum())
    med_cnt = int((fdf["waste_risk"] == "MEDIUM").sum())
    low_cnt = int((fdf["waste_risk"] == "LOW").sum())

    n1, n2, n3, n4 = st.columns(4)
    with n1:
        st.markdown(render_kpi_card("🗑️", "Current Waste Units", format_int(curr_waste_units), f"waste_units · {as_of}", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with n2:
        st.markdown(render_kpi_card("🔴", "High Waste Risk", f"{high_cnt:,}", f"waste_risk = HIGH · {as_of}", RED_CRIT, "rgba(240,82,82,0.16)", RED_CRIT), unsafe_allow_html=True)
    with n3:
        st.markdown(render_kpi_card("🟠", "Medium Waste Risk", f"{med_cnt:,}", f"waste_risk = MEDIUM · {as_of}", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with n4:
        st.markdown(render_kpi_card("🟢", "Low Waste Risk", f"{low_cnt:,}", f"waste_risk = LOW · {as_of}", EMERALD, "rgba(32,201,151,0.16)", EMERALD), unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Existing 4 KPI cards
    wm = model_meta.get("waste", {}).get("metrics", {})
    pred_total = float(fdf["predicted_future_waste_7_days"].sum())
    high_pending = fdf[(fdf["waste_risk"] == "HIGH") & (fdf["pending_orders"] > 0)].copy()
    est_loss_total = float(fdf["estimated_cost_loss"].sum()) if has_cost else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi_card("♻️", "Predicted 7-Day Waste", format_int(pred_total), "Total forecast units", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with k2:
        loss_val = format_inr(est_loss_total) if has_cost else "N/A"
        st.markdown(render_kpi_card("💰", "Estimated Cost Loss (7d)", loss_val, "predicted waste × unit cost", RED_CRIT, "rgba(240,82,82,0.16)", RED_CRIT), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("🔥", "HIGH Risk w/ Pending Orders", f"{len(high_pending)}", "Suggested: Review pending order", RED_CRIT, "rgba(240,82,82,0.16)", RED_CRIT), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("⚡", "Test R² / WAPE (saved model)", f"{wm.get('R2', 0):.4f}", f"WAPE: {wm.get('WAPE', 0):.2f}% · waste_risk_model.pkl", EMERALD, "rgba(32,201,151,0.16)", EMERALD), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Highlight HIGH risk items with pending orders > 0
    with st.container(border=True):
        render_section_title(
            f"🚨 HIGH Waste Risk Items with Pending Orders ({len(high_pending)})",
            "Rule-based suggestion: Review pending order (not automatic cancel). Estimated cost loss = predicted waste units × unit cost.",
        )
        if not high_pending.empty:
            hp = high_pending.sort_values("predicted_future_waste_7_days", ascending=False).copy()
            hp["Action"] = "Review pending order"
            hp["Pred Waste (7d)"] = hp["predicted_future_waste_7_days"].round(1)
            hp["Est. Cost Loss (₹)"] = hp["estimated_cost_loss"].round(0) if has_cost else None
            hp = hp.rename(
                columns={
                    "product_name": "Product",
                    "store_id": "Store",
                    "waste_risk": "Risk",
                    "pending_orders": "Pending Orders",
                    "current_stock": "Current Stock",
                    "category": "Category",
                }
            )
            h_cols = [c for c in ["Product", "Store", "Risk", "Action", "Pending Orders", "Current Stock", "Pred Waste (7d)", "Est. Cost Loss (₹)", "Category"] if c in hp.columns and hp[c].notna().any()]
            st.dataframe(hp[h_cols], width="stretch", hide_index=True, height=250)
        else:
            st.info("No HIGH waste risk items with pending orders match the current filter.")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if fdf.empty:
        st.info("No waste prediction records match the current filter.")
        return

    c1, c2 = st.columns([1.05, 1.2])
    with c1:
        with st.container(border=True):
            render_section_title("📦 Predicted 7-Day Waste by Category", f"Snapshot: {as_of}")
            cg = fdf.groupby("category", as_index=False)["predicted_future_waste_7_days"].sum().sort_values("predicted_future_waste_7_days", ascending=True)
            fig_c = go.Figure(
                go.Bar(
                    x=cg["predicted_future_waste_7_days"],
                    y=cg["category"],
                    orientation="h",
                    marker_color=ORANGE_WARN,
                    text=[f"{v:,.0f}" for v in cg["predicted_future_waste_7_days"]],
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
                )
            )
            apply_plotly_theme(fig_c, height=285, show_legend=False)
            fig_c.update_xaxes(range=[0, cg["predicted_future_waste_7_days"].max() * 1.25])
            st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})

    with c2:
        with st.container(border=True):
            t_as_of = fmt_date(test_df["date"].max()) if not test_df.empty else "N/A"
            render_section_title("📈 Actual vs Predicted 7-Day Waste (Test)", f"Test dates through {t_as_of} (straight lines, no fill)")
            if not test_df.empty:
                tdf = test_df.copy()
                if sel_store != "All Stores":
                    tdf = tdf[tdf["store_id"] == sel_store]
                if sel_cat != "All Categories":
                    tdf = tdf[tdf["category"] == sel_cat]
                if search_q.strip():
                    q = search_q.strip().lower()
                    tdf = tdf[
                        tdf["product_name"].astype(str).str.lower().str.contains(q, na=False)
                        | tdf["product_id"].astype(str).str.lower().str.contains(q, na=False)
                    ]
                if tdf.empty:
                    st.info("No test rows match the current filter.")
                else:
                    daily = (
                        tdf.groupby("date", as_index=False)
                        .agg(actual=("actual_future_waste_7_days", "sum"), predicted=("predicted_future_waste_7_days", "sum"))
                        .sort_values("date")
                    )
                    fig_t = go.Figure()
                    fig_t.add_trace(go.Scatter(x=daily["date"], y=daily["actual"], name="Actual 7-Day Waste", mode="lines", line=dict(color=RED_CRIT, width=2.2)))
                    fig_t.add_trace(go.Scatter(x=daily["date"], y=daily["predicted"], name="Predicted 7-Day Waste", mode="lines", line=dict(color=EMERALD, width=2.2)))
                    apply_plotly_theme(fig_t, height=285)
                    fig_t.update_xaxes(tickformat="%d %b")
                    fig_t.update_yaxes(title_text="Units")
                    st.plotly_chart(fig_t, width="stretch", config={"displayModeBar": False})
            else:
                st.info("waste_test_predictions.csv not available.")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_section_title("📋 All Operational 7-Day Waste Predictions", f"Data as of {as_of} — Raw values kept in CSV export.")
        tbl = fdf.sort_values("predicted_future_waste_7_days", ascending=False).copy()
        tbl["Action"] = tbl.apply(lambda r: "Review pending order" if (r["waste_risk"] == "HIGH" and r["pending_orders"] > 0) else "Monitor", axis=1)
        tbl["Date"] = tbl["date"].apply(fmt_date)
        tbl["Forecast Window"] = tbl["forecast_start_date"].apply(fmt_date) + " – " + tbl["forecast_end_date"].apply(fmt_date)
        tbl["Pred Waste (7d)"] = tbl["predicted_future_waste_7_days"].round(1)
        if has_cost:
            tbl["Unit Cost (₹)"] = tbl["unit_cost"].round(2)
            tbl["Est. Cost Loss (₹)"] = tbl["estimated_cost_loss"].round(0)
        tbl = tbl.rename(
            columns={
                "product_name": "Product",
                "store_id": "Store",
                "waste_risk": "Risk",
                "category": "Category",
                "current_stock": "Current Stock",
                "pending_orders": "Pending Orders",
                "waste_units": "Today Waste Units",
                "product_id": "Product ID",
            }
        )
        cols = [
            c for c in [
                "Product", "Store", "Risk", "Action", "Pred Waste (7d)",
                "Est. Cost Loss (₹)", "Unit Cost (₹)", "Pending Orders",
                "Current Stock", "Category", "Forecast Window", "Date", "Product ID"
            ] if c in tbl.columns
        ]
        st.dataframe(tbl[cols], width="stretch", hide_index=True, height=340)
        st.download_button(
            "⬇️ Download Waste Predictions (Raw CSV)",
            data=fdf.to_csv(index=False).encode("utf-8"),
            file_name="waste_predictions_filtered.csv",
            mime="text/csv",
        )

    if not comp_df.empty:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            render_section_title("🏆 Waste Model Comparison (Validation Split)", "From waste_model_comparison.csv — all metrics evaluated on Validation split (50k train sample).")
            cs = comp_df.sort_values("WAPE", ascending=True)
            fig_m = go.Figure(
                go.Bar(
                    x=cs["WAPE"],
                    y=cs["Model"],
                    orientation="h",
                    marker_color=[EMERALD if i == 0 else "#2C567A" for i in range(len(cs))],
                    text=[f"{v:.2f}%" for v in cs["WAPE"]],
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
                )
            )
            apply_plotly_theme(fig_m, height=230, show_legend=False)
            fig_m.update_yaxes(autorange="reversed", showgrid=False)
            fig_m.update_xaxes(title_text="Validation WAPE %", range=[0, cs["WAPE"].max() * 1.25])
            st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False})
            st.dataframe(cs, width="stretch", hide_index=True)
