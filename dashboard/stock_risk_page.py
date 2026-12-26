"""
Stock Risk Identification page powered by models/stock_risk_model.pkl,
outputs/reports/stock_risk_predictions.csv, and stock_risk_model_comparison.csv.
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
from dashboard.data_service import ASSETS_DIR


def _display_reason(row) -> str:
    """
    Improve label for Medium items whose raw reason is 'Normal stock position'
    ONLY because modules/stock_risk_identification.py classifies
    0.35 <= stockout_probability < 0.70 (threshold * 0.5 to threshold) as Medium.
    """
    raw = str(row.get("risk_reason", ""))
    lvl = str(row.get("risk_level", ""))
    prob = row.get("stockout_probability")
    if lvl == "Medium" and raw == "Normal stock position" and pd.notna(prob) and 0.35 <= float(prob) < 0.70:
        return "Moderate ML stockout probability (0.35–0.70)"
    return raw


def render_stock_risk(
    sales_df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    model_meta: dict[str, dict[str, Any]],
) -> None:
    df = tables.get("stock_risk", pd.DataFrame()).copy()
    comp_df = tables.get("stock_comp", pd.DataFrame()).copy()

    if df.empty:
        render_page_banner(
            title="Stock Risk Identification",
            quote="The right stock, at the right time.",
            image_path=ASSETS_DIR / "banner_stock_risk.jpg",
        )
        st.warning("stock_risk_predictions.csv not found.")
        return

    latest_date = df["date"].max()
    as_of = fmt_date(latest_date)
    render_page_banner(
        title="Stock Risk Identification",
        quote="The right stock, at the right time.",
        image_path=ASSETS_DIR / "banner_stock_risk.jpg",
        
    )

    sel_store = st.session_state.get("global_store", "All Stores")
    sel_prod = st.session_state.get("global_product", "All Products")
    f1, f2, f3 = st.columns([1.0, 1.1, 1.4])
    with f1:
        view_mode = st.selectbox("Snapshot", ["Latest Date", "All Test Dates"], index=0, key="sr_view")
    with f2:
        sel_risk = st.multiselect("Risk Level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"], key="sr_risk")
    with f3:
        search_txt = st.text_input("Search Product / ID", placeholder="e.g. Milk, Curd, PRD001", key="sr_search")

    fdf = df[df["date"] == latest_date].copy() if view_mode == "Latest Date" else df.copy()
    if sel_store != "All Stores":
        fdf = fdf[fdf["store_id"] == sel_store]
    if sel_prod != "All Products":
        fdf = fdf[fdf["product_name"] == sel_prod]
    if sel_risk:
        fdf = fdf[fdf["risk_level"].isin(sel_risk)]
    if search_txt.strip():
        q = search_txt.strip().lower()
        fdf = fdf[
            fdf["product_name"].astype(str).str.lower().str.contains(q, na=False)
            | fdf["product_id"].astype(str).str.lower().str.contains(q, na=False)
        ]

    snap_label = as_of if view_mode == "Latest Date" else f"All Test ({fmt_date(fdf['date'].min())} – {fmt_date(fdf['date'].max())})" if not fdf.empty else as_of
    counts = fdf["risk_level"].value_counts()
    high_n = int(counts.get("High", 0))
    med_n = int(counts.get("Medium", 0))
    low_n = int(counts.get("Low", 0))

    # 4 NEW Cards: High Risk, Medium Risk, Low Risk, Expiry Alerts (N/A — no expiry/shelf-life column)
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        st.markdown(render_kpi_card("🔴", "High Risk", f"{high_n:,}", f"risk_level = High · {snap_label}", RED_CRIT, "rgba(240,82,82,0.16)", RED_CRIT), unsafe_allow_html=True)
    with n2:
        st.markdown(render_kpi_card("🟠", "Medium Risk", f"{med_n:,}", f"risk_level = Medium · {snap_label}", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with n3:
        st.markdown(render_kpi_card("🟢", "Low Risk", f"{low_n:,}", f"risk_level = Low · {snap_label}", EMERALD, "rgba(32,201,151,0.16)", EMERALD), unsafe_allow_html=True)
    with n4:
        st.markdown(render_kpi_card("⏳", "Expiry Alerts", "N/A", "No expiry or shelf-life column in CSVs", BLUE_SECONDARY, "rgba(56,189,248,0.16)", BLUE_SECONDARY), unsafe_allow_html=True)

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Existing KPI cards (model metrics only — no repeated High/Medium/Low counts)
    sm = model_meta.get("stock", {}).get("metrics", {})
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        acc = sm.get("Accuracy")
        st.markdown(render_kpi_card("🎯", "Test Accuracy (saved model)", f"{acc*100:.2f}%" if acc is not None else "—", "Source: stock_risk_model.pkl", BLUE_SECONDARY, "rgba(56,189,248,0.16)", BLUE_SECONDARY), unsafe_allow_html=True)
    with k2:
        prec = sm.get("Precision")
        st.markdown(render_kpi_card("📌", "Test Precision (saved model)", f"{prec*100:.2f}%" if prec is not None else "—", "Threshold = 0.70", EMERALD, "rgba(32,201,151,0.16)", EMERALD), unsafe_allow_html=True)
    with k3:
        rec = sm.get("Recall")
        st.markdown(render_kpi_card("🔎", "Test Recall (saved model)", f"{rec*100:.2f}%" if rec is not None else "—", f"ROC-AUC: {sm.get('ROC_AUC', 0):.4f}" if sm.get("ROC_AUC") is not None else "—", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with k4:
        f1_m = sm.get("F1")
        st.markdown(render_kpi_card("⚖️", "Test F1 Score (saved model)", f"{f1_m*100:.2f}%" if f1_m is not None else "—", f"PR-AUC: {sm.get('PR_AUC', 0):.4f}" if sm.get("PR_AUC") is not None else "—", EMERALD, "rgba(16,185,129,0.16)", EMERALD), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    if fdf.empty:
        st.info("No stock risk records match the current filter.")
        return

    fdf_disp = fdf.copy()
    fdf_disp["display_reason"] = fdf_disp.apply(_display_reason, axis=1)

    c1, c2 = st.columns([1.05, 1.2])
    with c1:
        with st.container(border=True):
            render_section_title("📋 Risk Reason Breakdown", "Medium 'Normal stock position' rows labelled per code rule: 0.35 ≤ prob < 0.70")
            reasons = fdf_disp["display_reason"].value_counts().reset_index()
            reasons.columns = ["Reason", "Count"]
            fig_r = go.Figure(
                go.Bar(
                    x=reasons["Count"],
                    y=reasons["Reason"],
                    orientation="h",
                    marker_color=BLUE_SECONDARY,
                    text=reasons["Count"],
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
                )
            )
            apply_plotly_theme(fig_r, height=270, show_legend=False)
            fig_r.update_yaxes(autorange="reversed", showgrid=False)
            fig_r.update_xaxes(range=[0, reasons["Count"].max() * 1.22])
            st.plotly_chart(fig_r, width="stretch", config={"displayModeBar": False})

    with c2:
        with st.container(border=True):
            render_section_title("🏬 Risk Distribution by Store", f"Snapshot: {as_of if view_mode == 'Latest Date' else 'All Test Dates'}")
            sg = fdf.groupby(["store_id", "risk_level"]).size().unstack(fill_value=0)
            fig_s = go.Figure()
            for lvl, color in [("High", RED_CRIT), ("Medium", ORANGE_WARN), ("Low", EMERALD)]:
                if lvl in sg.columns:
                    fig_s.add_trace(go.Bar(name=lvl, x=sg.index, y=sg[lvl], marker_color=color))
            fig_s.update_layout(barmode="stack")
            apply_plotly_theme(fig_s, height=270, show_legend=True)
            fig_s.update_yaxes(title_text="Product-Store Rows")
            st.plotly_chart(fig_s, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        render_section_title("⚠️ Detailed Stock Risk Alerts", f"Data as of {as_of} — Raw values preserved in CSV export.")
        tbl = fdf_disp.sort_values(["risk_level", "stockout_probability"], ascending=[True, False]).copy()
        tbl["Date"] = tbl["date"].apply(fmt_date)
        tbl["Stock Cover (d)"] = tbl["stock_cover_estimate"].round(1)
        tbl["Stockout Prob"] = tbl["stockout_probability"].round(3)
        tbl = tbl.rename(
            columns={
                "product_name": "Product",
                "store_id": "Store",
                "risk_level": "Risk",
                "display_reason": "Reason",
                "current_stock": "Current Stock",
                "supplier_lead_time": "Lead Time (d)",
                "product_id": "Product ID",
            }
        )
        show_cols = [c for c in ["Product", "Store", "Risk", "Reason", "Date", "Current Stock", "Stock Cover (d)", "Lead Time (d)", "Stockout Prob", "Product ID"] if c in tbl.columns]
        st.dataframe(tbl[show_cols].head(500), width="stretch", hide_index=True, height=340)
        st.download_button(
            "⬇️ Download Stock Risk Table (Raw CSV)",
            data=fdf.to_csv(index=False).encode("utf-8"),
            file_name="stock_risk_filtered.csv",
            mime="text/csv",
        )

    if not comp_df.empty:
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            render_section_title("🏆 Stock Risk Model Comparison (Validation Split)", "From stock_risk_model_comparison.csv — all metrics evaluated on Validation split.")
            fig_m = go.Figure(
                go.Bar(
                    x=comp_df["PR_AUC"],
                    y=comp_df["Model"],
                    orientation="h",
                    marker_color=[EMERALD if i == 0 else "#2C567A" for i in range(len(comp_df))],
                    text=[f"{v:.4f}" for v in comp_df["PR_AUC"]],
                    textposition="outside",
                    textfont=dict(color=TEXT_MAIN, size=11),
                )
            )
            apply_plotly_theme(fig_m, height=230, show_legend=False)
            fig_m.update_yaxes(autorange="reversed", showgrid=False)
            fig_m.update_xaxes(title_text="Validation PR-AUC", range=[0, comp_df["PR_AUC"].max() * 1.25])
            st.plotly_chart(fig_m, width="stretch", config={"displayModeBar": False})
            st.dataframe(comp_df, width="stretch", hide_index=True)
