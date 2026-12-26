"""
Demand Forecasting page powered by models/best_demand_model.pkl,
outputs/predictions/demand_predictions.csv, smart_order_future_demand.csv,
and outputs/reports/demand_model_comparison.csv.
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
    TEXT_MAIN,
    apply_plotly_theme,
    fmt_date,
    render_kpi_card,
    render_page_banner,
    render_section_title,
)
from dashboard.data_service import ASSETS_DIR, compute_product_lookup, format_int


def render_demand_forecasting(
    sales_df: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    model_meta: dict[str, dict[str, Any]],
) -> None:
    pred_df = tables.get("demand_pred", pd.DataFrame()).copy()
    future_df = tables.get("future_demand", pd.DataFrame()).copy()
    comp_df = tables.get("demand_comp", pd.DataFrame()).copy()

    as_of = fmt_date(pred_df["date"].max()) if not pred_df.empty else "N/A"
    render_page_banner(
        title="Demand Forecasting",
        quote="Know tomorrow's demand today.",
        image_path=ASSETS_DIR / "banner_demand.jpg",
        
    )

    if pred_df.empty:
        st.warning("demand_predictions.csv not found.")
        return

    lookup = compute_product_lookup(sales_df)
    if not lookup.empty:
        pred_df = pred_df.merge(lookup, on="product_id", how="left")
        if not future_df.empty:
            future_df = future_df.merge(lookup, on="product_id", how="left")

    # Global sidebar Store & Product filters + page search
    sel_store = st.session_state.get("global_store", "All Stores")
    sel_prod = st.session_state.get("global_product", "All Products")
    search_q = st.text_input("Search Product / ID", placeholder="e.g. Curd, PRD001", key="df_search")

    fdf = pred_df.copy()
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

    # Filter future_df by store/product/search as well so new cards always match
    ff = future_df.copy()
    if not ff.empty:
        if sel_store != "All Stores":
            ff = ff[ff["store_id"] == sel_store]
        if sel_prod != "All Products" and "product_name" in ff.columns:
            ff = ff[ff["product_name"] == sel_prod]
        if search_q.strip():
            q = search_q.strip().lower()
            ff = ff[
                ff["product_name"].astype(str).str.lower().str.contains(q, na=False)
                | ff["product_id"].astype(str).str.lower().str.contains(q, na=False)
            ]

    # 4 NEW Cards (follow store filter and show data date)
    test_date_range = (
        f"{fmt_date(fdf['date'].min())} – {fmt_date(fdf['date'].max())}"
        if not fdf.empty
        else as_of
    )
    total_actual_test = float(fdf["units_sold"].sum()) if not fdf.empty else 0.0
    total_pred_test = float(fdf["predicted_demand"].sum()) if not fdf.empty else 0.0

    f_dec10 = (
        float(ff[ff["date"] == pd.Timestamp("2026-12-10")]["predicted_demand"].sum())
        if not ff.empty
        else None
    )
    f_dec11 = (
        float(ff[ff["date"] == pd.Timestamp("2026-12-11")]["predicted_demand"].sum())
        if not ff.empty
        else None
    )

    n1, n2, n3, n4 = st.columns(4)
    with n1:
        st.markdown(
            render_kpi_card(
                "📊",
                "Total Actual Demand (test)",
                format_int(total_actual_test) if not fdf.empty else "N/A",
                f"units_sold · {test_date_range}",
                BLUE_SECONDARY,
                "rgba(56,189,248,0.16)",
                BLUE_SECONDARY,
            ),
            unsafe_allow_html=True,
        )
    with n2:
        st.markdown(
            render_kpi_card(
                "🤖",
                "Total Predicted Demand (test)",
                format_int(total_pred_test) if not fdf.empty else "N/A",
                f"predicted_demand · {test_date_range}",
                EMERALD,
                "rgba(32,201,151,0.16)",
                EMERALD,
            ),
            unsafe_allow_html=True,
        )
    with n3:
        st.markdown(
            render_kpi_card(
                "📅",
                "Forecast 10 Dec",
                format_int(f_dec10) if f_dec10 is not None else "N/A",
                "10 Dec 2026 · predicted_demand",
                EMERALD,
                "rgba(16,185,129,0.16)",
                EMERALD,
            ),
            unsafe_allow_html=True,
        )
    with n4:
        st.markdown(
            render_kpi_card(
                "📅",
                "Forecast 11 Dec",
                format_int(f_dec11) if f_dec11 is not None else "N/A",
                "11 Dec 2026 · predicted_demand",
                ORANGE_WARN,
                "rgba(245,166,35,0.16)",
                ORANGE_WARN,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Existing KPI cards (saved .pkl final test metrics)
    dm = model_meta.get("demand", {}).get("metrics", {})
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi_card("🎯", "Test WAPE (saved model)", f"{dm.get('WAPE', 0):.2f}%", f"best_demand_model.pkl · as of {as_of}", EMERALD, "rgba(32,201,151,0.16)", EMERALD), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card("📏", "Test MAE (units)", f"{dm.get('MAE', 0):.2f}", f"best_demand_model.pkl · as of {as_of}", BLUE_SECONDARY, "rgba(56,189,248,0.16)", BLUE_SECONDARY), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card("📉", "Test RMSE (units)", f"{dm.get('RMSE', 0):.2f}", f"best_demand_model.pkl · as of {as_of}", ORANGE_WARN, "rgba(245,166,35,0.16)", ORANGE_WARN), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card("⚡", "Test R² Score", f"{dm.get('R2', 0):.4f}", f"Model: {model_meta.get('demand', {}).get('model_name', 'XGBoost')}", EMERALD, "rgba(16,185,129,0.16)", EMERALD), unsafe_allow_html=True)

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # Actual vs Predicted (unsmoothed, no area fill)
    with st.container(border=True):
        scope = sel_prod if sel_prod != "All Products" else "All Selected Products"
        render_section_title(f"📊 Actual vs Predicted Demand — {scope}", "Test period daily totals (straight lines, no smoothing or area fill)")
        if fdf.empty:
            st.info("No demand prediction rows match the current filter.")
        else:
            daily = (
                fdf.groupby("date", as_index=False)
                .agg(
                    actual=("units_sold", "sum"),
                    predicted=("predicted_demand", "sum"),
                    baseline=("baseline_prediction", "sum"),
                )
                .sort_values("date")
            )
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=daily["date"], y=daily["actual"], name="Actual Units Sold", mode="lines", line=dict(color=BLUE_SECONDARY, width=2.2)))
            fig.add_trace(go.Scatter(x=daily["date"], y=daily["predicted"], name="XGBoost Predicted", mode="lines", line=dict(color=EMERALD, width=2.2)))
            fig.add_trace(go.Scatter(x=daily["date"], y=daily["baseline"], name="7-Day Baseline", mode="lines", line=dict(color=ORANGE_WARN, width=1.6, dash="dot")))
            apply_plotly_theme(fig, height=320)
            fig.update_xaxes(tickformat="%d %b")
            fig.update_yaxes(title_text="Units")
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    c_l, c_r = st.columns([1.15, 1.0])
    with c_l:
        with st.container(border=True):
            render_section_title(
                "🏆 Demand Model Comparison (Validation WAPE)",
                "From demand_model_comparison.csv: MAE/RMSE/WAPE/R2 are Validation split; Test_* columns are final Test split.",
            )
            if not comp_df.empty:
                cs = comp_df.sort_values("WAPE", ascending=True)
                fig_c = go.Figure(
                    go.Bar(
                        x=cs["WAPE"],
                        y=cs["Model"],
                        orientation="h",
                        marker_color=[EMERALD if bool(s) else "#2C567A" for s in cs.get("Selected", [False] * len(cs))],
                        text=[f"{v:.2f}%" for v in cs["WAPE"]],
                        textposition="outside",
                        textfont=dict(color=TEXT_MAIN, size=11),
                    )
                )
                apply_plotly_theme(fig_c, height=310, show_legend=False)
                fig_c.update_yaxes(autorange="reversed", showgrid=False)
                fig_c.update_xaxes(title_text="Validation WAPE %", range=[0, cs["WAPE"].max() * 1.22])
                st.plotly_chart(fig_c, width="stretch", config={"displayModeBar": False})

                disp = cs.rename(
                    columns={
                        "MAE": "Val MAE",
                        "RMSE": "Val RMSE",
                        "WAPE": "Val WAPE %",
                        "R2": "Val R²",
                        "Test_MAE": "Test MAE",
                        "Test_RMSE": "Test RMSE",
                        "Test_WAPE": "Test WAPE %",
                        "Test_R2": "Test R²",
                        "Training_Time_Seconds": "Train Sec",
                    }
                )
                show_cols = [c for c in ["Model", "Val WAPE %", "Val MAE", "Val R²", "Test WAPE %", "Test MAE", "Test R²", "Selected"] if c in disp.columns]
                st.dataframe(disp[show_cols], width="stretch", hide_index=True, height=220)
            else:
                st.info("demand_model_comparison.csv not found.")

    with c_r:
        with st.container(border=True):
            if not future_df.empty:
                fd_dates = sorted(future_df["date"].dropna().unique())
                d_range = f"{fmt_date(fd_dates[0])} – {fmt_date(fd_dates[-1])}" if fd_dates else "N/A"
                render_section_title(
                    f"🔮 Future Demand Forecast ({len(fd_dates)} days available)",
                    f"Only {d_range} exist in smart_order_future_demand.csv.",
                )
                if ff.empty:
                    st.info("No future forecast rows match the current filter.")
                else:
                    fdaily = ff.groupby("date", as_index=False)["predicted_demand"].sum().sort_values("date")
                    fig_f = go.Figure(
                        go.Bar(
                            x=[fmt_date(d) for d in fdaily["date"]],
                            y=fdaily["predicted_demand"],
                            marker_color=EMERALD,
                            text=[f"{format_int(v)}" for v in fdaily["predicted_demand"]],
                            textposition="outside",
                            textfont=dict(color=TEXT_MAIN, size=12),
                        )
                    )
                    apply_plotly_theme(fig_f, height=230, show_legend=False)
                    fig_f.update_yaxes(title_text="Forecast Units", range=[0, fdaily["predicted_demand"].max() * 1.25])
                    st.plotly_chart(fig_f, width="stretch", config={"displayModeBar": False})

                    tbl = ff.copy()
                    tbl["Date"] = tbl["date"].apply(fmt_date)
                    tbl["Forecast Units"] = tbl["predicted_demand"].round(1)
                    tbl = tbl.rename(columns={"product_name": "Product", "store_id": "Store", "product_id": "Product ID"})
                    show_c = [c for c in ["Product", "Store", "Date", "Forecast Units", "Product ID"] if c in tbl.columns]
                    st.dataframe(tbl[show_c].sort_values("Forecast Units", ascending=False).head(100), width="stretch", hide_index=True, height=265)
            else:
                render_section_title("🔮 Future Demand Forecast")
                st.info("smart_order_future_demand.csv not found.")

    st.download_button(
        "⬇️ Download Filtered Demand Predictions (Raw CSV)",
        data=fdf.to_csv(index=False).encode("utf-8"),
        file_name="demand_predictions_filtered.csv",
        mime="text/csv",
    )
