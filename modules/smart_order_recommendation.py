
import sys
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error
)

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset


MODEL_PATH = (
    PROJECT_ROOT / "models" /
    "best_demand_model.pkl"
)

PREDICTION_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" /
    "demand_predictions.csv"
)

RECOMMENDATION_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" /
    "smart_order_recommendations.csv"
)

BACKTEST_PATH = (
    PROJECT_ROOT / "outputs" / "reports" /
    "smart_order_backtest.csv"
)

# ==========================================
# CONFIGURATION
# ==========================================

# Approximately 95% one-sided service level
SERVICE_LEVEL_Z = 1.65

# ORDER SOON buffer
ORDER_SOON_BUFFER_DAYS = 2.0


# ==========================================
# LOAD SAVED DEMAND MODEL
# ==========================================

def load_demand_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Demand model not found: {MODEL_PATH}\n"
            "Run demand_forecasting.py first."
        )

    saved = joblib.load(MODEL_PATH)

    model = saved["model"]
    preprocessor = saved["preprocessor"]
    features = saved["features"]

    print(
        "Loaded model:",
        saved.get("model_name", "XGBoost")
    )

    print(
        "Saved model metrics:",
        saved.get("metrics", {})
    )

    return model, preprocessor, features


# ==========================================
# FUTURE FEATURE GENERATION
# ==========================================

def build_future_feature_row(
    latest_row,
    history,
    forecast_date
):

    row = latest_row.to_dict()

    date = pd.Timestamp(forecast_date)

    # Calendar features
    row["year"] = date.year
    row["month"] = date.month
    row["day"] = date.day
    row["day_of_week"] = date.day_of_week

    row["week_of_year"] = int(
        date.isocalendar().week
    )

    row["is_weekend"] = int(
        date.day_of_week >= 5
    )

    row["quarter"] = date.quarter

    # Demand lags
    for lag in [1, 7, 14, 30]:

        row[f"demand_lag_{lag}"] = (
            history[-lag]
            if len(history) >= lag
            else np.nan
        )

    # Rolling features
    for window in [7, 14, 30]:

        values = history[-window:]

        if len(values) >= 3:

            row[
                f"demand_rolling_mean_{window}_observations"
            ] = float(np.mean(values))

            row[
                f"demand_rolling_std_{window}_observations"
            ] = float(
                np.std(values, ddof=1)
            )

        else:

            row[
                f"demand_rolling_mean_{window}_observations"
            ] = np.nan

            row[
                f"demand_rolling_std_{window}_observations"
            ] = np.nan

    # Model feature aliases
    row["previous_7_mean"] = (
        row["demand_rolling_mean_7_observations"]
    )

    row["previous_30_mean"] = (
        row["demand_rolling_mean_30_observations"]
    )

    row["demand_growth_7_vs_30"] = (
        row["previous_7_mean"]
        - row["previous_30_mean"]
        if pd.notna(row["previous_7_mean"])
        and pd.notna(row["previous_30_mean"])
        else np.nan
    )

    row["demand_volatility_30"] = (
        row["demand_rolling_std_30_observations"]
    )

    return row


# ==========================================
# RECURSIVE FUTURE DEMAND FORECAST
# ==========================================

def forecast_future_demand(
    df,
    model,
    preprocessor,
    features,
    horizon
):

    print(
        "\n========== FUTURE DEMAND FORECAST =========="
    )

    all_forecasts = []

    df["date"] = pd.to_datetime(df["date"])

    for (product_id, store_id), group in df.groupby(
        ["product_id", "store_id"]
    ):

        group = group.sort_values("date")

        latest = group.iloc[-1]

        history = (
            pd.to_numeric(
                group["units_sold"],
                errors="coerce"
            )
            .dropna()
            .astype(float)
            .tolist()
        )

        last_date = pd.Timestamp(
            latest["date"]
        )

        for day in range(1, horizon + 1):

            forecast_date = (
                last_date + pd.Timedelta(days=day)
            )

            row = build_future_feature_row(
                latest,
                history,
                forecast_date
            )

            X_future = pd.DataFrame(
                [row]
            )[features]

            X_processed = preprocessor.transform(
                X_future
            )

            prediction = max(
                0.0,
                float(
                    model.predict(X_processed)[0]
                )
            )

            all_forecasts.append({

                "date": forecast_date,
                "product_id": product_id,
                "store_id": store_id,
                "predicted_demand": prediction

            })

            # Recursive prediction update
            history.append(prediction)

    forecast_df = pd.DataFrame(
        all_forecasts
    )

    print(
        "Future forecast records:",
        len(forecast_df)
    )

    print(
        "Forecast start:",
        forecast_df["date"].min()
    )

    print(
        "Forecast end:",
        forecast_df["date"].max()
    )

    return forecast_df


# ==========================================
# SMART ORDER CALCULATION
# ==========================================

def calculate_order_recommendations(
    latest_df,
    forecast_df
):

    results = []

    for _, row in latest_df.iterrows():

        product_id = row["product_id"]
        store_id = row["store_id"]

        lead_time = max(
            1,
            int(row["supplier_lead_time"])
            if pd.notna(row["supplier_lead_time"])
            else 1
        )

        matching_forecasts = forecast_df[
            (forecast_df["product_id"] == product_id)
            &
            (forecast_df["store_id"] == store_id)
        ].sort_values("date")

        matching_forecasts = (
            matching_forecasts.head(lead_time)
        )

        if len(matching_forecasts) < lead_time:
            continue

        # Lead-time demand
        lead_time_demand = float(
            matching_forecasts[
                "predicted_demand"
            ].clip(lower=0).sum()
        )

        average_daily_demand = (
            lead_time_demand / lead_time
        )

        # Demand volatility
        volatility = row[
            "demand_volatility_30"
        ]

        if pd.isna(volatility):
            volatility = 0.0

        volatility = max(
            0.0,
            float(volatility)
        )

        # Safety stock
        safety_stock = (
            SERVICE_LEVEL_Z
            * volatility
            * np.sqrt(lead_time)
        )

        # Reorder point
        reorder_point = (
            lead_time_demand + safety_stock
        )

        # Inventory position
        current_stock = max(
            0.0,
            float(row["current_stock"])
            if pd.notna(row["current_stock"])
            else 0.0
        )

        pending_orders = max(
            0.0,
            float(row["pending_orders"])
            if pd.notna(row["pending_orders"])
            else 0.0
        )

        stock_position = (
            current_stock + pending_orders
        )

        # Recommended order quantity
        recommended_order = max(
            0.0,
            reorder_point - stock_position
        )

        recommended_order_qty = int(
            np.ceil(recommended_order)
        )

        # Days of stock cover
        if average_daily_demand > 0:

            days_stock_cover = (
                stock_position /
                average_daily_demand
            )

            reorder_cover_days = (
                reorder_point /
                average_daily_demand
            )

            days_until_reorder = max(
                0.0,
                days_stock_cover -
                reorder_cover_days
            )

        else:

            days_stock_cover = np.inf
            reorder_cover_days = np.inf
            days_until_reorder = np.inf

        # Three action categories
        if recommended_order_qty > 0:

            action = "REORDER NOW"

        elif (
            average_daily_demand > 0
            and days_stock_cover <= (
                reorder_cover_days
                + ORDER_SOON_BUFFER_DAYS
            )
        ):

            action = "ORDER SOON"

        else:

            action = "NO ORDER"

        # Save results
        results.append({

            "recommendation_date": row["date"],

            "product_id": product_id,

            "product_name": row.get(
                "product_name", ""
            ),

            "store_id": store_id,

            "current_stock": current_stock,

            "pending_orders": pending_orders,

            "stock_position": stock_position,

            "supplier_lead_time": lead_time,

            "lead_time_demand": round(
                lead_time_demand, 2
            ),

            "average_daily_demand": round(
                average_daily_demand, 2
            ),

            "demand_volatility": round(
                volatility, 2
            ),

            "safety_stock": round(
                safety_stock, 2
            ),

            "reorder_point": round(
                reorder_point, 2
            ),

            "days_stock_cover": (
                round(days_stock_cover, 2)
                if np.isfinite(days_stock_cover)
                else np.nan
            ),

            "reorder_cover_days": (
                round(reorder_cover_days, 2)
                if np.isfinite(reorder_cover_days)
                else np.nan
            ),

            "days_until_reorder": (
                round(days_until_reorder, 2)
                if np.isfinite(days_until_reorder)
                else np.nan
            ),

            "recommended_order_qty": (
                recommended_order_qty
            ),

            "expected_delivery_date": (
                pd.Timestamp(row["date"])
                + pd.Timedelta(days=lead_time)
            ),

            "action": action

        })

    return pd.DataFrame(results)


# ==========================================
# HISTORICAL BACKTEST
# ==========================================

def run_historical_backtest(
    features_df,
    predictions_df
):

    print(
        "\n========== HISTORICAL BACKTEST =========="
    )

    required_features = [
        "date",
        "product_id",
        "store_id",
        "current_stock",
        "pending_orders",
        "supplier_lead_time",
        "demand_volatility_30"
    ]

    inventory = features_df[
        required_features
    ].copy()

    inventory["date"] = pd.to_datetime(
        inventory["date"]
    )

    predictions_df = predictions_df.copy()

    predictions_df["date"] = pd.to_datetime(
        predictions_df["date"]
    )

    merged = predictions_df.merge(
        inventory,
        on=[
            "date",
            "product_id",
            "store_id"
        ],
        how="inner",
        validate="one_to_one"
    )

    merged = merged.sort_values(
        [
            "product_id",
            "store_id",
            "date"
        ]
    ).reset_index(drop=True)

    results = []

    for (product_id, store_id), group in merged.groupby(
        ["product_id", "store_id"]
    ):

        group = group.sort_values(
            "date"
        ).reset_index(drop=True)

        date_map = {
            pd.Timestamp(r["date"]): r
            for _, r in group.iterrows()
        }

        for _, row in group.iterrows():

            lead_time = max(
                1,
                int(row["supplier_lead_time"])
                if pd.notna(row["supplier_lead_time"])
                else 1
            )

            start_date = (
                pd.Timestamp(row["date"])
                + pd.Timedelta(days=1)
            )

            future_dates = [
                start_date + pd.Timedelta(days=i)
                for i in range(lead_time)
            ]

            if not all(
                d in date_map
                for d in future_dates
            ):
                continue

            future_rows = [
                date_map[d]
                for d in future_dates
            ]

            predicted_ltd = sum(
                max(
                    0.0,
                    float(r["predicted_demand"])
                )
                for r in future_rows
            )

            if any(
                pd.isna(r["units_sold"])
                for r in future_rows
            ):
                continue

            actual_ltd = sum(
                max(
                    0.0,
                    float(r["units_sold"])
                )
                for r in future_rows
            )

            volatility = row[
                "demand_volatility_30"
            ]

            if pd.isna(volatility):
                volatility = 0.0

            volatility = max(
                0.0,
                float(volatility)
            )

            safety_stock = (
                SERVICE_LEVEL_Z
                * volatility
                * np.sqrt(lead_time)
            )

            reorder_point = (
                predicted_ltd + safety_stock
            )

            stock_position = (
                max(
                    0.0,
                    float(row["current_stock"])
                )
                +
                max(
                    0.0,
                    float(row["pending_orders"])
                )
            )

            recommended_qty = max(
                0.0,
                reorder_point - stock_position
            )

            actual_required_qty = max(
                0.0,
                actual_ltd
                + safety_stock
                - stock_position
            )

            results.append({

                "date": row["date"],

                "product_id": product_id,

                "store_id": store_id,

                "lead_time": lead_time,

                "stock_position": stock_position,

                "predicted_lead_time_demand": (
                    predicted_ltd
                ),

                "actual_lead_time_demand": (
                    actual_ltd
                ),

                "safety_stock": safety_stock,

                "reorder_point": reorder_point,

                "recommended_order_qty": (
                    np.ceil(recommended_qty)
                ),

                "actual_required_order_qty": (
                    np.ceil(actual_required_qty)
                ),

                "recommended_reorder": int(
                    recommended_qty > 0
                ),

                "actual_stockout_risk": int(
                    actual_ltd > stock_position
                )

            })

    backtest = pd.DataFrame(results)

    if backtest.empty:

        print(
            "No complete backtest periods available."
        )

        return backtest

    BACKTEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    backtest.to_csv(
        BACKTEST_PATH,
        index=False
    )

    y_true = backtest[
        "actual_stockout_risk"
    ]

    y_pred = backtest[
        "recommended_reorder"
    ]

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    order_mae = mean_absolute_error(
        backtest["actual_required_order_qty"],
        backtest["recommended_order_qty"]
    )

    print(
        "Backtest records:",
        len(backtest)
    )

    print(
        "Reorder precision:",
        round(precision, 4)
    )

    print(
        "Stockout-risk recall:",
        round(recall, 4)
    )

    print(
        "F1 score:",
        round(f1, 4)
    )

    print(
        "Order quantity MAE:",
        round(order_mae, 2)
    )

    print(
        "Backtest saved:",
        BACKTEST_PATH
    )

    return backtest


# ==========================================
# MAIN
# ==========================================

def main():

    start_time = time.time()

    print(
        "\n========== SMART ORDER RECOMMENDATION STARTED =========="
    )

    # --------------------------------------
    # LOAD DATA FROM POSTGRESQL
    # --------------------------------------

    print(
        "\n========== LOADING RETAIL FEATURES =========="
    )

    df = load_dataset(
        source="postgresql",
        table_name="retail_features",
        show_summary=False
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", "product_id", "store_id"]
    ).copy()

    df = df.sort_values(
        ["product_id", "store_id", "date"]
    ).reset_index(drop=True)

    print(
        "PostgreSQL dataset shape:",
        df.shape
    )

    print(
        "Date range:",
        df["date"].min().date(),
        "to",
        df["date"].max().date()
    )

    # --------------------------------------
    # LOAD TRAINED DEMAND MODEL
    # --------------------------------------

    model, preprocessor, features = (
        load_demand_model()
    )

    missing_features = [
        col for col in features
        if col not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing demand model features: {missing_features}"
        )

    # --------------------------------------
    # HISTORICAL BACKTEST
    # --------------------------------------

    if PREDICTION_PATH.exists():

        print(
            "\nLoading historical demand predictions..."
        )

        predictions = pd.read_csv(
            PREDICTION_PATH
        )

        print(
            "Historical prediction records:",
            len(predictions)
        )

        run_historical_backtest(
            df.copy(),
            predictions
        )

    else:

        print(
            "Historical predictions not found. "
            "Backtest skipped."
        )

    # --------------------------------------
    # LATEST INVENTORY SNAPSHOT
    # --------------------------------------

    latest_date = df["date"].max()

    latest_df = (
        df[df["date"] == latest_date]
        .copy()
        .sort_values(
            ["product_id", "store_id"]
        )
    )

    print(
        "\nLatest inventory date:",
        latest_date
    )

    print(
        "Latest inventory records:",
        len(latest_df)
    )

    # --------------------------------------
    # MAXIMUM SUPPLIER LEAD TIME
    # --------------------------------------

    max_lead_time = int(
        pd.to_numeric(
            latest_df["supplier_lead_time"],
            errors="coerce"
        )
        .fillna(1)
        .clip(lower=1)
        .max()
    )

    print(
        "Maximum supplier lead time:",
        max_lead_time
    )

    # --------------------------------------
    # FUTURE DEMAND FORECAST
    # --------------------------------------

    future_forecasts = forecast_future_demand(
        df,
        model,
        preprocessor,
        features,
        max_lead_time
    )

    # --------------------------------------
    # SMART ORDER RECOMMENDATIONS
    # --------------------------------------

    recommendations = (
        calculate_order_recommendations(
            latest_df,
            future_forecasts
        )
    )

    if recommendations.empty:

        raise ValueError(
            "No recommendations generated. "
            "Check inventory and forecast data."
        )

    # --------------------------------------
    # SAVE RECOMMENDATIONS
    # --------------------------------------

    RECOMMENDATION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    recommendations.to_csv(
        RECOMMENDATION_PATH,
        index=False
    )

    # --------------------------------------
    # SAVE FUTURE FORECASTS
    # --------------------------------------

    future_forecast_path = (
        PROJECT_ROOT / "outputs" / "predictions" /
        "smart_order_future_demand.csv"
    )

    future_forecasts.to_csv(
        future_forecast_path,
        index=False
    )

    # --------------------------------------
    # SMART ORDER SUMMARY
    # --------------------------------------

    reorder_now_count = int(
        (
            recommendations["action"]
            == "REORDER NOW"
        ).sum()
    )

    order_soon_count = int(
        (
            recommendations["action"]
            == "ORDER SOON"
        ).sum()
    )

    no_order_count = int(
        (
            recommendations["action"]
            == "NO ORDER"
        ).sum()
    )

    total_order_qty = int(
        recommendations[
            "recommended_order_qty"
        ].sum()
    )

    print(
        "\n========== SMART ORDER SUMMARY =========="
    )

    print(
        "Total products/stores:",
        len(recommendations)
    )

    print(
        "REORDER NOW:",
        reorder_now_count
    )

    print(
        "ORDER SOON:",
        order_soon_count
    )

    print(
        "NO ORDER:",
        no_order_count
    )

    print(
        "Total recommended order quantity:",
        total_order_qty
    )

    # --------------------------------------
    # REORDER NOW DETAILS
    # --------------------------------------

    print(
        "\n========== REORDER NOW =========="
    )

    print(
        recommendations[
            recommendations["action"] == "REORDER NOW"
        ]
        .sort_values(
            "recommended_order_qty",
            ascending=False
        )
        .head(15)
        .to_string(index=False)
    )

    # --------------------------------------
    # ORDER SOON DETAILS
    # --------------------------------------

    print(
        "\n========== ORDER SOON =========="
    )

    print(
        recommendations[
            recommendations["action"] == "ORDER SOON"
        ]
        .sort_values(
            "days_until_reorder",
            ascending=True
        )
        .head(15)
        .to_string(index=False)
    )

    # --------------------------------------
    # NO ORDER DETAILS
    # --------------------------------------

    print(
        "\n========== NO ORDER =========="
    )

    print(
        recommendations[
            recommendations["action"] == "NO ORDER"
        ]
        .head(10)
        .to_string(index=False)
    )

    # --------------------------------------
    # OUTPUT PATHS
    # --------------------------------------

    print(
        "\nSaved recommendations:",
        RECOMMENDATION_PATH
    )

    print(
        "Saved future forecasts:",
        future_forecast_path
    )

    elapsed = round(
        time.time() - start_time,
        2
    )

    print(
        "\nTotal execution time:",
        elapsed,
        "seconds"
    )

    print(
        "\n========== SMART ORDER RECOMMENDATION COMPLETED =========="
    )


if __name__ == "__main__":
    main()
