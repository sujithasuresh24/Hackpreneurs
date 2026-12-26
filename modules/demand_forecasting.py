
import sys
import time
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset
from utils.model_evaluation import chronological_split

try:
    from xgboost import XGBRegressor
except ImportError:
    raise ImportError(
        "XGBoost is not installed. Run: pip install xgboost"
    )


# ==========================================
# PATHS
# ==========================================

MODEL_PATH = (
    PROJECT_ROOT / "models" / "best_demand_model.pkl"
)

PREDICTION_PATH = (
    PROJECT_ROOT / "outputs" / "predictions" /
    "demand_predictions.csv"
)

TARGET = "units_sold"


# ==========================================
# FEATURES
# ==========================================

NUMERIC_FEATURES = [
    "year", "month", "day", "day_of_week", "week_of_year",
    "is_weekend", "quarter", "price", "selling_price",
    "discount_percentage", "promotion", "holiday_flag",
    "supplier_lead_time", "demand_lag_1", "demand_lag_7",
    "demand_lag_14", "demand_lag_30",
    "demand_rolling_mean_7_observations",
    "demand_rolling_std_7_observations",
    "demand_rolling_mean_14_observations",
    "demand_rolling_std_14_observations",
    "demand_rolling_mean_30_observations",
    "demand_rolling_std_30_observations",
    "previous_7_mean", "previous_30_mean",
    "demand_growth_7_vs_30", "demand_volatility_30"
]

CATEGORICAL_FEATURES = [
    "product_id", "store_id", "category",
    "brand", "supplier_id"
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    denominator = np.abs(actual).sum()

    wape = (
        np.abs(actual - predicted).sum()
        / denominator * 100
        if denominator > 0 else np.nan
    )

    r2 = r2_score(actual, predicted)

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "WAPE": round(float(wape), 4),
        "R2": round(float(r2), 4)
    }


# ==========================================
# PREPROCESSOR
# ==========================================

def make_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor


# ==========================================
# BEST MODEL
# ==========================================

def create_best_model():

    return XGBRegressor(
        n_estimators=200,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        n_jobs=4,
        random_state=42,
        verbosity=0
    )


# ==========================================
# MAIN
# ==========================================

def main():

    total_start = time.time()

    print("\n========== DEMAND FORECASTING ==========")

    # LOAD DATA FROM POSTGRESQL

    print("\n========== LOADING DATA ==========")

    df = load_dataset(
        source="postgresql",
        table_name="retail_features",
        show_summary=False
    )

    required = [TARGET, "date"] + FEATURES

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    )

    df[TARGET] = pd.to_numeric(
        df[TARGET], errors="coerce"
    )

    df = df.dropna(
        subset=["date", TARGET]
    ).copy()

    df = df.sort_values(
        "date"
    ).reset_index(drop=True)

    print("Dataset shape:", df.shape)

    # CHRONOLOGICAL SPLIT

    print("\n========== CHRONOLOGICAL SPLIT ==========")

    train_df, test_df = chronological_split(df)

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Training or testing dataset is empty."
        )

    # FEATURES AND TARGET

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    # PREPROCESSING

    print("\n========== PREPROCESSING ==========")

    preprocessor = make_preprocessor()

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("Preprocessing completed.")

    # TRAIN ONLY BEST MODEL

    print("\n========== TRAINING BEST MODEL ==========")
    print("Selected model: XGBoost")

    model = create_best_model()

    start = time.time()

    model.fit(
        X_train_processed,
        y_train
    )

    training_time = round(
        time.time() - start, 2
    )

    print(
        "Training completed in:",
        training_time,
        "seconds"
    )

    # TEST PREDICTIONS

    print("\n========== FINAL TEST EVALUATION ==========")

    predictions = np.maximum(
        model.predict(X_test_processed),
        0
    )

    metrics = calculate_metrics(
        y_test,
        predictions
    )

    for name, value in metrics.items():
        print(f"{name}: {value}")

    # SAVE MODEL

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_model = {
        "model": model,
        "preprocessor": preprocessor,
        "features": FEATURES,
        "target": TARGET,
        "model_name": "XGBoost",
        "metrics": metrics
    }

    joblib.dump(
        saved_model,
        MODEL_PATH
    )

    print("\nSaved model:", MODEL_PATH)

    # SAVE PREDICTIONS

    PREDICTION_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    prediction_df = test_df[
        ["date", "product_id", "store_id", TARGET]
    ].copy()

    prediction_df["predicted_demand"] = predictions

    prediction_df["baseline_prediction"] = (
        test_df["previous_7_mean"]
        .fillna(train_df[TARGET].median())
        .clip(lower=0)
        .values
    )

    prediction_df.to_csv(
        PREDICTION_PATH,
        index=False
    )

    print("\nSaved predictions:", PREDICTION_PATH)

    print("\n========== DEMAND FORECASTING COMPLETED ==========")

    print(
        "Total execution time:",
        round(time.time() - total_start, 2),
        "seconds"
    )


if __name__ == "__main__":
    main()
