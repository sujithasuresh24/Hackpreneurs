
import pickle
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset


MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "waste_risk_model.pkl"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "predictions"
    / "current_waste_risk_predictions.csv"
)


# --------------------------------------------------
# 1. LOAD TRAINED MODEL
# --------------------------------------------------

def load_model():

    print("\n========== LOADING TRAINED WASTE MODEL ==========")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    with open(MODEL_PATH, "rb") as file:
        bundle = pickle.load(file)

    required_keys = [
        "model",
        "features",
        "low_risk_threshold",
        "high_risk_threshold"
    ]

    for key in required_keys:

        if key not in bundle:
            raise ValueError(
                f"Model bundle missing key: {key}"
            )

    if "future_waste_7_days" in bundle["features"]:
        raise ValueError(
            "Target leakage detected: target column is in model features."
        )

    print("Model:", bundle.get("model_name", "Unknown"))
    print("Number of features:", len(bundle["features"]))
    print("Low risk threshold:", bundle["low_risk_threshold"])
    print("High risk threshold:", bundle["high_risk_threshold"])
    print("Model loaded successfully.")

    return bundle


# --------------------------------------------------
# 2. LOAD LATEST INVENTORY DATA FROM POSTGRESQL
# --------------------------------------------------

def load_inventory():

    print("\n========== LOADING INVENTORY DATA ==========")

    df = load_dataset(
        source="postgresql",
        table_name="retail_features",
        show_summary=False
    )

    required_columns = [
        "date",
        "product_id",
        "store_id",
        "product_name",
        "category",
        "current_stock",
        "pending_orders",
        "waste_units"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing inventory columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "date",
            "product_id",
            "store_id"
        ]
    ).copy()

    df = df.sort_values(
        [
            "product_id",
            "store_id",
            "date"
        ]
    ).reset_index(drop=True)

    # Validate duplicate product-store-date records

    duplicate_count = df.duplicated(
        subset=[
            "date",
            "product_id",
            "store_id"
        ]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate "
            "product-store-date records."
        )

    print("Dataset records:", len(df))

    print(
        "Dataset date range:",
        df["date"].min().date(),
        "to",
        df["date"].max().date()
    )

    return df


# --------------------------------------------------
# 3. CREATE HISTORICAL WASTE FEATURES
# --------------------------------------------------

def create_historical_waste_features(df):

    print("\n========== CREATING WASTE HISTORY FEATURES ==========")

    group_columns = [
        "product_id",
        "store_id"
    ]

    df["waste_units"] = pd.to_numeric(
        df["waste_units"],
        errors="coerce"
    )

    grouped = df.groupby(
        group_columns,
        sort=False
    )["waste_units"]

    # Previous waste observations only

    df["waste_lag_1"] = grouped.shift(1)

    df["waste_lag_7"] = grouped.shift(7)

    df["waste_lag_14"] = grouped.shift(14)

    df["waste_lag_30"] = grouped.shift(30)

    # Rolling means exclude current observation

    df["waste_rolling_mean_7"] = grouped.transform(
        lambda values:
        values.shift(1).rolling(
            window=7,
            min_periods=7
        ).mean()
    )

    df["waste_rolling_mean_30"] = grouped.transform(
        lambda values:
        values.shift(1).rolling(
            window=30,
            min_periods=30
        ).mean()
    )

    print("Waste lag features created: 4")

    print("Waste rolling features created: 2")

    print(
        "Missing waste history features:",
        df[
            [
                "waste_lag_1",
                "waste_lag_7",
                "waste_lag_14",
                "waste_lag_30",
                "waste_rolling_mean_7",
                "waste_rolling_mean_30"
            ]
        ].isna().sum().sum()
    )

    return df


# --------------------------------------------------
# 4. GET LATEST INVENTORY
# --------------------------------------------------

def get_latest_inventory(df):

    latest_date = df["date"].max()

    latest_df = df[
        df["date"] == latest_date
    ].copy()

    if latest_df.empty:
        raise ValueError(
            "No records found for latest inventory date."
        )

    print("\nLatest inventory date:", latest_date.date())

    print(
        "Latest product-store records:",
        len(latest_df)
    )

    print(
        "Unique products:",
        latest_df["product_id"].nunique()
    )

    print(
        "Unique stores:",
        latest_df["store_id"].nunique()
    )

    return latest_df, latest_date


# --------------------------------------------------
# 5. ASSIGN WASTE RISK
# --------------------------------------------------

def assign_risk(
    predictions,
    low_threshold,
    high_threshold
):

    conditions = [
        predictions < low_threshold,
        predictions < high_threshold
    ]

    choices = [
        "LOW",
        "MEDIUM"
    ]

    return np.select(
        conditions,
        choices,
        default="HIGH"
    )


# --------------------------------------------------
# 6. OPERATIONAL WASTE PREDICTION
# --------------------------------------------------

def run_operational_prediction():

    print("\n========== WASTE OPERATIONAL PREDICTION ==========")

    # Load model

    bundle = load_model()

    model = bundle["model"]

    features = bundle["features"]

    low_threshold = float(
        bundle["low_risk_threshold"]
    )

    high_threshold = float(
        bundle["high_risk_threshold"]
    )

    # Load inventory from PostgreSQL

    df = load_inventory()

    # Recreate historical waste features

    df = create_historical_waste_features(df)

    # Get latest inventory

    latest_df, latest_date = get_latest_inventory(df)

    # Validate model input columns

    missing_features = [
        col for col in features
        if col not in latest_df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_latest = latest_df[features].copy()

    print("\n========== MODEL INPUT VALIDATION ==========")

    print("Expected features:", len(features))

    print("Actual features:", X_latest.shape[1])

    if X_latest.shape[1] != len(features):
        raise ValueError(
            "Model input feature count mismatch."
        )

    # Generate predictions

    print(
        "\n========== GENERATING 7-DAY WASTE PREDICTIONS =========="
    )

    predictions = model.predict(
        X_latest
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    predictions = np.maximum(
        predictions,
        0
    )

    if len(predictions) != len(latest_df):
        raise ValueError(
            "Prediction count does not match inventory records."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Invalid prediction values detected."
        )

    # --------------------------------------------------
    # BUILD RESULT DATAFRAME
    # --------------------------------------------------

    result = latest_df[
        [
            "date",
            "product_id",
            "store_id",
            "product_name",
            "category",
            "current_stock",
            "pending_orders",
            "waste_units"
        ]
    ].copy()

    result["predicted_future_waste_7_days"] = predictions

    result["forecast_start_date"] = (
        latest_date + pd.Timedelta(days=1)
    )

    result["forecast_end_date"] = (
        latest_date + pd.Timedelta(days=7)
    )

    result["waste_risk"] = assign_risk(
        predictions,
        low_threshold,
        high_threshold
    )

    result["risk_threshold_low"] = low_threshold

    result["risk_threshold_high"] = high_threshold

    result = result.sort_values(
        "predicted_future_waste_7_days",
        ascending=False
    ).reset_index(drop=True)

    # --------------------------------------------------
    # RISK SUMMARY
    # --------------------------------------------------

    print("\n========== CURRENT WASTE RISK SUMMARY ==========")

    risk_summary = (
        result["waste_risk"]
        .value_counts()
        .reindex(
            ["HIGH", "MEDIUM", "LOW"],
            fill_value=0
        )
    )

    print(risk_summary)

    print(
        "\nTotal predicted 7-day waste:",
        round(
            result[
                "predicted_future_waste_7_days"
            ].sum(),
            2
        )
    )

    print(
        "\nAverage predicted 7-day waste:",
        round(
            result[
                "predicted_future_waste_7_days"
            ].mean(),
            2
        )
    )

    # --------------------------------------------------
    # TOP 10 HIGH WASTE PRODUCTS
    # --------------------------------------------------

    print("\n========== TOP 10 HIGH WASTE PRODUCTS ==========")

    print(
        result[
            [
                "product_id",
                "product_name",
                "store_id",
                "current_stock",
                "predicted_future_waste_7_days",
                "waste_risk"
            ]
        ].head(10).to_string(index=False)
    )

    # --------------------------------------------------
    # SAVE OPERATIONAL PREDICTIONS
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        "\nOperational predictions saved:"
    )

    print(OUTPUT_PATH)

    print("\nForecast period:")

    print(
        (latest_date + pd.Timedelta(days=1)).date(),
        "to",
        (latest_date + pd.Timedelta(days=7)).date()
    )

    print(
        "\n========== OPERATIONAL WASTE PREDICTION COMPLETED =========="
    )

    return result


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

if __name__ == "__main__":

    run_operational_prediction()
