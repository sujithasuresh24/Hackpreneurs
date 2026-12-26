
import time
import pickle
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset


MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "waste_risk_model.pkl"
)

PREDICTION_PATH = (
    PROJECT_ROOT / "outputs" / "predictions"
    / "waste_test_predictions.csv"
)

METRICS_PATH = (
    PROJECT_ROOT / "outputs" / "reports"
    / "waste_test_metrics.csv"
)

TARGET = "future_waste_7_days"


# --------------------------------------------------
# 1. FEATURES
# --------------------------------------------------

CATEGORICAL_FEATURES = [
    "product_id",
    "store_id",
    "product_name",
    "category",
    "brand",
    "supplier_id"
]

NUMERIC_FEATURES = [
    "price",
    "selling_price",
    "discount_percentage",
    "unit_cost",
    "promotion",
    "holiday_flag",
    "opening_stock",
    "pending_orders",
    "supplier_lead_time",
    "year",
    "month",
    "day",
    "day_of_week",
    "week_of_year",
    "is_weekend",
    "quarter",
    "demand_lag_1",
    "demand_lag_7",
    "demand_lag_14",
    "demand_lag_30",
    "demand_rolling_mean_7_observations",
    "demand_rolling_std_7_observations",
    "demand_rolling_mean_14_observations",
    "demand_rolling_std_14_observations",
    "demand_rolling_mean_30_observations",
    "demand_rolling_std_30_observations",
    "demand_growth_7_vs_30",
    "demand_volatility_30",
    "waste_lag_1",
    "waste_lag_7",
    "waste_lag_14",
    "waste_lag_30",
    "waste_rolling_mean_7",
    "waste_rolling_mean_30"
]

FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


# --------------------------------------------------
# 2. LOAD DATA FROM POSTGRESQL
# --------------------------------------------------

def load_data():

    print("\n========== LOADING WASTE DATA ==========")

    df = load_dataset(
        source="postgresql",
        table_name="future_waste",
        show_summary=False
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    df = df.dropna(
        subset=["date", TARGET]
    ).copy()

    df = df.sort_values(
        ["date", "product_id", "store_id"]
    ).reset_index(drop=True)

    missing = [
        col for col in FEATURES
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features in PostgreSQL table: {missing}"
        )

    print("Dataset shape:", df.shape)

    print(
        "Date range:",
        df["date"].min().date(),
        "to",
        df["date"].max().date()
    )

    print("Total features:", len(FEATURES))

    print(
        "Missing target values:",
        df[TARGET].isna().sum()
    )

    return df


# --------------------------------------------------
# 3. CHRONOLOGICAL DATA SPLIT
# --------------------------------------------------

def chronological_split(df):

    print("\n========== CHRONOLOGICAL DATA SPLIT ==========")

    unique_dates = np.sort(
        df["date"].unique()
    )

    total_dates = len(unique_dates)

    if total_dates < 20:
        raise ValueError(
            "Insufficient unique dates for chronological split."
        )

    train_index = int(total_dates * 0.64)

    validation_index = int(total_dates * 0.80)

    train_end = pd.Timestamp(
        unique_dates[train_index - 1]
    )

    validation_end = pd.Timestamp(
        unique_dates[validation_index - 1]
    )

    validation_start = (
        train_end + pd.Timedelta(days=8)
    )

    test_start = (
        validation_end + pd.Timedelta(days=8)
    )

    train_df = df[
        df["date"] <= train_end
    ].copy()

    validation_df = df[
        (df["date"] >= validation_start)
        & (df["date"] <= validation_end)
    ].copy()

    test_df = df[
        df["date"] >= test_start
    ].copy()

    print("Training records:", len(train_df))

    print("Validation records:", len(validation_df))

    print("Testing records:", len(test_df))

    print("Training end:", train_end.date())

    print("Validation start:", validation_start.date())

    print("Validation end:", validation_end.date())

    print("Testing start:", test_start.date())

    if (
        train_df.empty
        or validation_df.empty
        or test_df.empty
    ):
        raise ValueError(
            "One of the chronological splits is empty."
        )

    return train_df, validation_df, test_df


# --------------------------------------------------
# 4. BUILD XGBOOST MODEL
# --------------------------------------------------

def build_model():

    from sklearn.compose import ColumnTransformer

    from sklearn.pipeline import Pipeline

    from sklearn.impute import SimpleImputer

    from sklearn.preprocessing import (
        OneHotEncoder,
        StandardScaler
    )

    from xgboost import XGBRegressor

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    model = XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        eval_metric="mae",
        tree_method="hist",
        n_jobs=-1,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


# --------------------------------------------------
# 5. CALCULATE MODEL METRICS
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):

    y_pred = np.maximum(
        y_pred,
        0
    )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    denominator = np.abs(y_true).sum()

    wape = (
        np.abs(y_true - y_pred).sum()
        / denominator
    ) * 100 if denominator else 0

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
        "R2": r2
    }


# --------------------------------------------------
# 6. ASSIGN WASTE RISK
# --------------------------------------------------

def assign_risk(
    predictions,
    low_threshold,
    high_threshold
):

    risk = []

    for value in predictions:

        if value >= high_threshold:

            risk.append("HIGH")

        elif value >= low_threshold:

            risk.append("MEDIUM")

        else:

            risk.append("LOW")

    return risk


# --------------------------------------------------
# 7. FINAL WASTE RISK ANALYSIS
# --------------------------------------------------

def run_waste_risk_analysis():

    start_time = time.time()

    print("\n========== WASTE RISK ANALYSIS ==========")

    # Load PostgreSQL dataset

    df = load_data()

    # Chronological split

    train_df, validation_df, test_df = (
        chronological_split(df)
    )

    # Combine training and validation

    train_validation_df = pd.concat(
        [
            train_df,
            validation_df
        ],
        ignore_index=True
    )

    print("\n========== FINAL MODEL TRAINING ==========")

    print(
        "Training + validation records:",
        len(train_validation_df)
    )

    print(
        "Testing records:",
        len(test_df)
    )

    X_train = train_validation_df[FEATURES]

    y_train = train_validation_df[TARGET]

    X_test = test_df[FEATURES]

    y_test = test_df[TARGET]

    # Risk thresholds from training data only

    low_threshold = y_train.quantile(0.33)

    high_threshold = y_train.quantile(0.66)

    print(
        "\nLow risk threshold:",
        round(low_threshold, 2)
    )

    print(
        "High risk threshold:",
        round(high_threshold, 2)
    )

    # Build model

    pipeline = build_model()

    print("\nTraining final XGBoost model...")

    pipeline.fit(
        X_train,
        y_train
    )

    print("Final model training completed.")

    # --------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------

    print("\n========== TEST PERFORMANCE ==========")

    predictions = pipeline.predict(
        X_test
    )

    predictions = np.maximum(
        predictions,
        0
    )

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    for name, value in metrics.items():

        if name == "WAPE":

            print(
                f"{name}: {value:.4f}%"
            )

        else:

            print(
                f"{name}: {value:.4f}"
            )

    # --------------------------------------------------
    # PREDICTION REPORT
    # --------------------------------------------------

    prediction_df = test_df[
        [
            "date",
            "product_id",
            "store_id",
            "product_name",
            "category",
            "waste_units"
        ]
    ].copy()

    prediction_df["actual_future_waste_7_days"] = (
        y_test.values
    )

    prediction_df["predicted_future_waste_7_days"] = (
        predictions
    )

    prediction_df["prediction_error"] = (
        prediction_df["actual_future_waste_7_days"]
        - prediction_df["predicted_future_waste_7_days"]
    )

    prediction_df["waste_risk"] = assign_risk(
        predictions,
        low_threshold,
        high_threshold
    )

    print("\n========== WASTE RISK SUMMARY ==========")

    print(
        prediction_df["waste_risk"].value_counts()
    )

    # --------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------

    PREDICTION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    print(
        "\nPredictions saved:",
        PREDICTION_PATH
    )

    # --------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------

    metrics_df = pd.DataFrame([
        {
            "Model": "XGBoost",
            **metrics,
            "Training_Records": len(train_validation_df),
            "Testing_Records": len(test_df)
        }
    ])

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_df.to_csv(
        METRICS_PATH,
        index=False
    )

    print(
        "Metrics saved:",
        METRICS_PATH
    )

    # --------------------------------------------------
    # SAVE MODEL BUNDLE
    # --------------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model_bundle = {
        "model": pipeline,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "model_name": "XGBoost",
        "metrics": metrics,
        "low_risk_threshold": float(low_threshold),
        "high_risk_threshold": float(high_threshold)
    }

    with open(
        MODEL_PATH,
        "wb"
    ) as file:

        pickle.dump(
            model_bundle,
            file
        )

    print(
        "\nModel saved:",
        MODEL_PATH
    )

    print(
        "\nTotal execution time:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print(
        "\n========== WASTE RISK ANALYSIS COMPLETED =========="
    )

    return (
        pipeline,
        metrics_df,
        prediction_df
    )


if __name__ == "__main__":

    run_waste_risk_analysis()
