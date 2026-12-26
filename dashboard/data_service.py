"""
Data loading and aggregation layer for the HackPreneurs dashboard.

Uses the project's existing PostgreSQL loader when available (with a fast
connectivity check so the UI never hangs offline) and falls back seamlessly
to the processed CSV datasets and ML prediction outputs.
"""

from __future__ import annotations

import json
import os
import pickle
import socket
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_CLEANED = BASE_DIR / "data" / "processed" / "retail_cleaned.csv"
PROCESSED_FEATURES = BASE_DIR / "data" / "processed" / "retail_features.csv"

PRED_DEMAND = BASE_DIR / "outputs" / "predictions" / "demand_predictions.csv"
PRED_SMART_ORDER = BASE_DIR / "outputs" / "predictions" / "smart_order_recommendations.csv"
PRED_FUTURE_DEMAND = BASE_DIR / "outputs" / "predictions" / "smart_order_future_demand.csv"
PRED_WASTE_CURRENT = BASE_DIR / "outputs" / "predictions" / "current_waste_risk_predictions.csv"
PRED_WASTE_TEST = BASE_DIR / "outputs" / "predictions" / "waste_test_predictions.csv"
PRED_WASTE_RISK = BASE_DIR / "outputs" / "predictions" / "waste_risk_predictions.csv"

REP_DEMAND_COMP = BASE_DIR / "outputs" / "reports" / "demand_model_comparison.csv"
REP_STOCK_COMP = BASE_DIR / "outputs" / "reports" / "stock_risk_model_comparison.csv"
REP_STOCK_PRED = BASE_DIR / "outputs" / "reports" / "stock_risk_predictions.csv"
REP_SMART_BACKTEST = BASE_DIR / "outputs" / "reports" / "smart_order_backtest.csv"
REP_WASTE_COMP = BASE_DIR / "outputs" / "reports" / "waste_model_comparison.csv"
REP_WASTE_TEST_METRICS = BASE_DIR / "outputs" / "reports" / "waste_test_metrics.csv"
REP_WASTE_RISK_METRICS = BASE_DIR / "outputs" / "reports" / "waste_risk_metrics.csv"
MODEL_METADATA_CACHE = BASE_DIR / "outputs" / "reports" / "model_metadata_cache.json"

MODEL_DEMAND = BASE_DIR / "models" / "best_demand_model.pkl"
MODEL_STOCK = BASE_DIR / "models" / "stock_risk_model.pkl"
MODEL_WASTE = BASE_DIR / "models" / "waste_risk_model.pkl"

ASSETS_DIR = BASE_DIR / "assets" / "images"


def is_postgres_reachable(timeout: float = 0.6) -> bool:
    """Fast TCP probe to avoid blocking the dashboard when PostgreSQL is offline."""
    try:
        from config.settings import DB_CONFIG

        host = DB_CONFIG.get("host") or "localhost"
        port = int(DB_CONFIG.get("port") or 5432)
        if not (DB_CONFIG.get("dbname") and DB_CONFIG.get("user") and DB_CONFIG.get("password")):
            return False
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
    except Exception:
        return False


def _read_csv_safe(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if parse_dates:
        for col in parse_dates:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


@st.cache_data(ttl=600, show_spinner=False)
def load_sales_data(prefer_db: bool = True) -> tuple[pd.DataFrame, str]:
    """
    Load cleaned retail sales dataset.
    Returns (DataFrame, source_label).
    """
    df = pd.DataFrame()
    source = "CSV Backup"

    if prefer_db and is_postgres_reachable():
        try:
            from utils.data_loader import load_from_postgresql

            df = load_from_postgresql("cleaned_sales")
            if not df.empty:
                source = "PostgreSQL"
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        df = _read_csv_safe(PROCESSED_CLEANED, parse_dates=["date"])
        source = "CSV Dataset"

    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        for col in ["units_sold", "selling_price", "unit_cost", "waste_units", "current_stock", "pending_orders"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        df["sales_value"] = df["units_sold"] * df["selling_price"]
        df["waste_value"] = df["waste_units"] * df["unit_cost"]

    return df, source


@st.cache_data(ttl=600, show_spinner=False)
def load_prediction_tables() -> dict[str, pd.DataFrame]:
    """Load all existing prediction and report CSV outputs."""
    return {
        "demand_pred": _read_csv_safe(PRED_DEMAND, ["date"]),
        "future_demand": _read_csv_safe(PRED_FUTURE_DEMAND, ["date"]),
        "smart_order": _read_csv_safe(PRED_SMART_ORDER, ["recommendation_date", "expected_delivery_date"]),
        "stock_risk": _read_csv_safe(REP_STOCK_PRED, ["date"]),
        "waste_current": _read_csv_safe(PRED_WASTE_CURRENT, ["date", "forecast_start_date", "forecast_end_date"]),
        "waste_test": _read_csv_safe(PRED_WASTE_TEST, ["date"]),
        "waste_risk_hist": _read_csv_safe(PRED_WASTE_RISK, ["date"]),
        "demand_comp": _read_csv_safe(REP_DEMAND_COMP),
        "stock_comp": _read_csv_safe(REP_STOCK_COMP),
        "smart_backtest": _read_csv_safe(REP_SMART_BACKTEST, ["date"]),
        "waste_comp": _read_csv_safe(REP_WASTE_COMP),
        "waste_test_metrics": _read_csv_safe(REP_WASTE_TEST_METRICS),
        "waste_risk_metrics": _read_csv_safe(REP_WASTE_RISK_METRICS),
    }


@st.cache_resource(show_spinner=False)
def load_model_metadata() -> dict[str, dict[str, Any]]:
    """Load lightweight metadata from JSON cache first (fast), falling back to .pkl files."""
    if MODEL_METADATA_CACHE.exists():
        try:
            data = json.loads(MODEL_METADATA_CACHE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass

    meta: dict[str, dict[str, Any]] = {}

    for key, path, loader in [
        ("demand", MODEL_DEMAND, joblib.load),
        ("stock", MODEL_STOCK, joblib.load),
    ]:
        if path.exists():
            try:
                bundle = loader(path)
                if isinstance(bundle, dict):
                    meta[key] = {
                        "model_name": bundle.get("model_name", key.title()),
                        "metrics": bundle.get("metrics", {}),
                        "feature_count": len(bundle.get("features", [])),
                        "threshold": bundle.get("threshold"),
                        "target": bundle.get("target"),
                    }
            except Exception as exc:
                meta[key] = {"error": str(exc)}

    if MODEL_WASTE.exists():
        try:
            with open(MODEL_WASTE, "rb") as f:
                bundle = pickle.load(f)
            if isinstance(bundle, dict):
                meta["waste"] = {
                    "model_name": bundle.get("model_name", "XGBoost"),
                    "metrics": bundle.get("metrics", {}),
                    "feature_count": len(bundle.get("features", [])),
                    "low_risk_threshold": bundle.get("low_risk_threshold"),
                    "high_risk_threshold": bundle.get("high_risk_threshold"),
                    "target": bundle.get("target"),
                }
        except Exception as exc:
            meta["waste"] = {"error": str(exc)}

    return meta


def format_inr(value: float, decimals: int = 0) -> str:
    """Format a number in Indian numbering style with rupee symbol (e.g. ₹25,96,613)."""
    if value is None or not np.isfinite(value):
        return "₹0"
    negative = value < 0
    value = abs(value)
    if decimals > 0:
        formatted = f"{value:.{decimals}f}"
        integer_part, decimal_part = formatted.split(".")
    else:
        integer_part = f"{round(value):.0f}"
        decimal_part = ""

    if len(integer_part) > 3:
        last_three = integer_part[-3:]
        rest = integer_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        integer_part = ",".join(groups) + "," + last_three

    sign = "-" if negative else ""
    suffix = f".{decimal_part}" if decimal_part else ""
    return f"{sign}₹{integer_part}{suffix}"


def format_int(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "0"
    return f"{int(round(value)):,}"


def compute_product_lookup(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Return unique (product_id, product_name, category) lookup."""
    if sales_df.empty:
        return pd.DataFrame(columns=["product_id", "product_name", "category"])
    cols = [c for c in ["product_id", "product_name", "category"] if c in sales_df.columns]
    return sales_df[cols].drop_duplicates(subset=["product_id"])
