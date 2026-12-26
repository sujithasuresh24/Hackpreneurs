
import sys
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset

from utils.stock_risk_comparison import (
    create_preprocessor,
    get_stock_models
)


# =====================================================
# PATHS
# =====================================================

MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "stock_risk_model.pkl"
)

PREDICTION_PATH = (
    PROJECT_ROOT / "outputs" / "reports"
    / "stock_risk_predictions.csv"
)


# =====================================================
# CONFIGURATION
# =====================================================

TARGET = "future_stockout_7_days"

BEST_MODEL_NAME = "Random Forest"
BEST_THRESHOLD = 0.70


NUMERIC_FEATURES = [
    "units_sold",
    "price",
    "selling_price",
    "discount_percentage",
    "unit_cost",
    "promotion",
    "holiday_flag",
    "opening_stock",
    "stock_received",
    "current_stock",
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
    "available_stock",
    "stock_position",
    "previous_7_mean",
    "previous_30_mean",
    "demand_growth_7_vs_30",
    "demand_volatility_30",
    "stock_cover_estimate"
]


CATEGORICAL_FEATURES = [
    "product_id",
    "store_id",
    "category",
    "brand",
    "supplier_id"
]


FEATURE_COLUMNS = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


# =====================================================
# CLASSIFICATION METRICS
# =====================================================

def calculate_classification_metrics(
    y_true,
    probabilities,
    threshold
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "Accuracy": round(
            accuracy_score(y_true, predictions), 4
        ),

        "Precision": round(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            ), 4
        ),

        "Recall": round(
            recall_score(
                y_true,
                predictions,
                zero_division=0
            ), 4
        ),

        "F1": round(
            f1_score(
                y_true,
                predictions,
                zero_division=0
            ), 4
        ),

        "PR_AUC": round(
            average_precision_score(
                y_true,
                probabilities
            ), 4
        ),

        "ROC_AUC": round(
            roc_auc_score(
                y_true,
                probabilities
            ), 4
        )
    }

    return metrics


# =====================================================
# CREATE FUTURE STOCKOUT TARGET
# =====================================================

def create_future_stockout_target(df):

    print(
        "\n========== CREATING FUTURE STOCKOUT TARGET =========="
    )

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["stockout_flag"] = pd.to_numeric(
        df["stockout_flag"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "date",
            "product_id",
            "store_id",
            "stockout_flag"
        ]
    )

    if not df["stockout_flag"].isin([0, 1]).all():

        raise ValueError(
            "stockout_flag must contain only 0 and 1."
        )

    df["stockout_flag"] = (
        df["stockout_flag"].astype(int)
    )

    df = df.sort_values(
        ["product_id", "store_id", "date"]
    ).reset_index(drop=True)

    grouped = df.groupby(
        ["product_id", "store_id"],
        sort=False
    )["stockout_flag"]

    future_flags = []

    for step in range(1, 8):

        future_flags.append(
            grouped.shift(-step).rename(
                f"future_{step}"
            )
        )

    future_data = pd.concat(
        [df, *future_flags],
        axis=1
    )

    future_columns = [
        f"future_{step}"
        for step in range(1, 8)
    ]

    future_data[TARGET] = (
        future_data[future_columns]
        .max(axis=1, skipna=False)
    )

    before = len(future_data)

    future_data = future_data.dropna(
        subset=[TARGET]
    ).copy()

    future_data[TARGET] = (
        future_data[TARGET].astype(int)
    )

    print("Original records:", before)

    print(
        "Records after target creation:",
        len(future_data)
    )

    print("\nTarget distribution:")

    print(
        future_data[TARGET].value_counts()
    )

    print(
        "\nFuture stockout percentage:",
        round(
            future_data[TARGET].mean() * 100, 2
        ),
        "%"
    )

    return future_data


# =====================================================
# CHRONOLOGICAL DATA SPLIT
# =====================================================

def chronological_stock_split(df):

    unique_dates = np.sort(
        df["date"].unique()
    )

    if len(unique_dates) < 10:

        raise ValueError(
            "Not enough unique dates for chronological splitting."
        )

    test_index = int(
        len(unique_dates) * 0.80
    )

    test_start = unique_dates[test_index]

    development_dates = unique_dates[:test_index]

    validation_index = int(
        len(development_dates) * 0.80
    )

    validation_start = (
        development_dates[validation_index]
    )

    train_df = df[
        df["date"] < validation_start
    ].copy()

    validation_df = df[
        (df["date"] >= validation_start)
        & (df["date"] < test_start)
    ].copy()

    test_df = df[
        df["date"] >= test_start
    ].copy()

    print(
        "\n========== CHRONOLOGICAL DATA SPLIT =========="
    )

    for name, part in [
        ("Training", train_df),
        ("Validation", validation_df),
        ("Testing", test_df)
    ]:

        print(f"\n{name} records:", len(part))

        if part.empty:

            raise ValueError(
                f"{name} dataset is empty."
            )

        print(
            f"{name} stockout rate:",
            round(
                part[TARGET].mean() * 100, 2
            ),
            "%"
        )

        if part[TARGET].nunique() < 2:

            raise ValueError(
                f"{name} data must contain both target classes."
            )

    print(
        "\nTraining end:",
        train_df["date"].max()
    )

    print(
        "Validation period:",
        validation_df["date"].min(),
        "to",
        validation_df["date"].max()
    )

    print(
        "Testing begins:",
        test_df["date"].min()
    )

    return train_df, validation_df, test_df


# =====================================================
# BUSINESS RISK CLASSIFICATION
# =====================================================

def apply_business_rules(
    df,
    probabilities,
    threshold
):

    result = df.copy()

    result["stockout_probability"] = probabilities

    result["predicted_stockout"] = (
        probabilities >= threshold
    ).astype(int)

    result["risk_level"] = "Low"

    result.loc[
        probabilities >= threshold,
        "risk_level"
    ] = "High"

    result.loc[
        (probabilities >= threshold * 0.5)
        & (probabilities < threshold),
        "risk_level"
    ] = "Medium"

    stock = pd.to_numeric(
        result["current_stock"],
        errors="coerce"
    ).fillna(0)

    cover = pd.to_numeric(
        result["stock_cover_estimate"],
        errors="coerce"
    )

    lead_time = pd.to_numeric(
        result["supplier_lead_time"],
        errors="coerce"
    ).fillna(0)

    result.loc[
        stock <= 0,
        "risk_level"
    ] = "High"

    result.loc[
        (stock > 0)
        & cover.notna()
        & (cover <= lead_time),
        "risk_level"
    ] = "High"

    medium_condition = (
        (stock > 0)
        & cover.notna()
        & (cover > lead_time)
        & (cover <= lead_time + 3)
        & (result["risk_level"] == "Low")
    )

    result.loc[
        medium_condition,
        "risk_level"
    ] = "Medium"

    result["risk_reason"] = (
        "Normal stock position"
    )

    result.loc[
        stock <= 0,
        "risk_reason"
    ] = "Current stock is zero"

    result.loc[
        (stock > 0)
        & cover.notna()
        & (cover <= lead_time),
        "risk_reason"
    ] = (
        "Stock cover is less than supplier lead time"
    )

    result.loc[
        medium_condition,
        "risk_reason"
    ] = (
        "Stock cover is close to supplier lead time"
    )

    ml_condition = (
        (result["predicted_stockout"] == 1)
        & (result["risk_level"] == "High")
        & (stock > 0)
        & (cover > lead_time)
    )

    result.loc[
        ml_condition,
        "risk_reason"
    ] = "ML model predicts future stockout"

    return result


# =====================================================
# MAIN
# =====================================================

def main():

    start_time = time.time()

    print(
        "\n========== STOCK RISK IDENTIFICATION =========="
    )

    # ---------------------------------------------
    # LOAD DATA FROM POSTGRESQL
    # ---------------------------------------------

    print("\n========== LOADING DATA ==========")

    df = load_dataset(
        source="postgresql",
        table_name="retail_features",
        show_summary=False
    )

    print("Dataset shape:", df.shape)

    required_columns = (
        [
            "date",
            "product_id",
            "store_id",
            "stockout_flag",
            "product_name"
        ]
        + FEATURE_COLUMNS
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # ---------------------------------------------
    # CREATE TARGET
    # ---------------------------------------------

    df = create_future_stockout_target(df)

    # ---------------------------------------------
    # CHRONOLOGICAL SPLIT
    # ---------------------------------------------

    train_df, validation_df, test_df = (
        chronological_stock_split(df)
    )

    # ---------------------------------------------
    # TRAIN + VALIDATION DATA
    # ---------------------------------------------

    development_df = pd.concat(
        [train_df, validation_df],
        ignore_index=True
    )

    X_development = development_df[
        FEATURE_COLUMNS
    ]

    y_development = development_df[
        TARGET
    ]

    # TEST DATA - RESERVED FOR FINAL EVALUATION

    X_test = test_df[
        FEATURE_COLUMNS
    ]

    y_test = test_df[
        TARGET
    ]

    # ---------------------------------------------
    # FINAL MODEL SELECTION
    # ---------------------------------------------

    print(
        "\n========== FINAL MODEL SELECTION =========="
    )

    print(
        "Selected model:",
        BEST_MODEL_NAME
    )

    print(
        "Selected threshold:",
        BEST_THRESHOLD
    )

    # ---------------------------------------------
    # CREATE PREPROCESSOR
    # ---------------------------------------------

    preprocessor = create_preprocessor()

    # ---------------------------------------------
    # GET RANDOM FOREST MODEL
    # ---------------------------------------------

    available_models = get_stock_models(
        y_development
    )

    if BEST_MODEL_NAME not in available_models:

        raise ValueError(
            f"{BEST_MODEL_NAME} not found. "
            f"Available models: "
            f"{list(available_models.keys())}"
        )

    selected_estimator = (
        available_models[BEST_MODEL_NAME]
    )

    final_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", selected_estimator)
        ]
    )

    # ---------------------------------------------
    # FINAL MODEL TRAINING
    # ---------------------------------------------

    print(
        "\n========== FINAL RANDOM FOREST TRAINING =========="
    )

    training_start = time.time()

    final_model.fit(
        X_development,
        y_development
    )

    training_time = (
        time.time() - training_start
    )

    print(
        "Final training time:",
        round(training_time, 2),
        "seconds"
    )

    print(
        "Random Forest training completed."
    )

    # ---------------------------------------------
    # FINAL TEST EVALUATION
    # ---------------------------------------------

    print(
        "\n========== FINAL TEST EVALUATION =========="
    )

    probabilities = final_model.predict_proba(
        X_test
    )[:, 1]

    metrics = calculate_classification_metrics(
        y_test,
        probabilities,
        BEST_THRESHOLD
    )

    for metric, value in metrics.items():

        print(f"{metric}: {value}")

    # ---------------------------------------------
    # SAVE FINAL MODEL
    # ---------------------------------------------

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model_package = {
        "model": final_model,
        "model_name": BEST_MODEL_NAME,
        "threshold": BEST_THRESHOLD,
        "features": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "target": TARGET,
        "metrics": metrics
    }

    joblib.dump(
        model_package,
        MODEL_PATH
    )

    print(
        "\nFinal model saved:",
        MODEL_PATH
    )

    # ---------------------------------------------
    # TEST PREDICTIONS
    # ---------------------------------------------

    report_columns = [
        "date",
        "product_id",
        "store_id",
        "product_name",
        "current_stock",
        "available_stock",
        "stock_position",
        "stock_cover_estimate",
        "supplier_lead_time",
        "units_sold",
        TARGET
    ]

    report = test_df[
        report_columns
    ].copy()

    report = apply_business_rules(
        report,
        probabilities,
        BEST_THRESHOLD
    )

    PREDICTION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(
        PREDICTION_PATH,
        index=False
    )

    # ---------------------------------------------
    # STOCK RISK SUMMARY
    # ---------------------------------------------

    print(
        "\n========== STOCK RISK SUMMARY =========="
    )

    print(
        report["risk_level"]
        .value_counts()
        .to_string()
    )

    print(
        "\nSaved predictions:",
        PREDICTION_PATH
    )

    print(
        "\n========== STOCK RISK IDENTIFICATION COMPLETED =========="
    )

    print(
        "Total execution time:",
        round(
            time.time() - start_time, 2
        ),
        "seconds"
    )


if __name__ == "__main__":

    main()
