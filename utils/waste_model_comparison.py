
import time
import warnings
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "reports" / "waste_model_comparison.csv"

TARGET = "future_waste_7_days"

MAX_TRAIN_ROWS = 50000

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


def load_data():

    print("\n========== LOADING FUTURE WASTE DATA ==========")

    df = load_dataset(
        source="postgresql",
        table_name="future_waste",
        show_summary=False
    )

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    df = df.dropna(subset=["date", TARGET])
    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset loaded from PostgreSQL.")
    print("Table: future_waste")
    print("Dataset shape:", df.shape)

    return df


def split_data(df):

    print("\n========== CHRONOLOGICAL DATA SPLIT ==========")

    unique_dates = np.sort(df["date"].unique())

    total_dates = len(unique_dates)

    train_index = int(total_dates * 0.64)
    validation_index = int(total_dates * 0.80)

    train_end = pd.Timestamp(unique_dates[train_index - 1])
    validation_end = pd.Timestamp(unique_dates[validation_index - 1])

    train_df = df[df["date"] <= train_end].copy()

    validation_start = train_end + pd.Timedelta(days=8)

    validation_df = df[
        (df["date"] >= validation_start) &
        (df["date"] <= validation_end)
    ].copy()

    test_start = validation_end + pd.Timedelta(days=8)

    test_df = df[df["date"] >= test_start].copy()

    print("Training records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Testing records reserved:", len(test_df))

    print("Training end date:", train_end.date())

    if train_df.empty or validation_df.empty or test_df.empty:
        raise ValueError("One of the chronological splits is empty.")

    return train_df, validation_df, test_df


def build_preprocessor():

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_transformer, NUMERIC_FEATURES),
        ("categorical", categorical_transformer, CATEGORICAL_FEATURES)
    ])


def get_models():

    models = {
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=80,
            max_depth=10,
            min_samples_leaf=5,
            max_features=0.8,
            n_jobs=-1,
            random_state=42
        ),

        "Ridge": Ridge(
            alpha=10,
            solver="lsqr"
        )
    }

    try:

        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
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

    except ImportError:

        print("XGBoost not installed. Skipping.")

    models["Random Forest"] = RandomForestRegressor(
        n_estimators=80,
        max_depth=10,
        min_samples_leaf=5,
        max_features=0.8,
        n_jobs=-1,
        random_state=42
    )

    return models


def calculate_metrics(y_true, y_pred):

    y_pred = np.maximum(y_pred, 0)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    denominator = np.abs(y_true).sum()

    wape = (
        np.abs(y_true - y_pred).sum() / denominator
    ) * 100 if denominator else 0

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape,
        "R2": r2
    }


def run_comparison():

    start_time = time.time()

    df = load_data()

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    missing_features = [
        col for col in all_features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    train_df, validation_df, test_df = split_data(df)

    if len(train_df) > MAX_TRAIN_ROWS:

        train_df = train_df.sample(
            n=MAX_TRAIN_ROWS,
            random_state=42
        ).sort_values("date")

        print(
            "\nTraining sample used:",
            len(train_df)
        )

    X_train = train_df[all_features]
    y_train = train_df[TARGET]

    X_validation = validation_df[all_features]
    y_validation = validation_df[TARGET]

    print("\n========== FAST WASTE MODEL COMPARISON ==========")

    print("Numeric features:", len(NUMERIC_FEATURES))
    print("Categorical features:", len(CATEGORICAL_FEATURES))
    print("Total features:", len(all_features))

    results = []

    models = get_models()

    for model_name, model in models.items():

        print(f"\n========== {model_name} ==========")

        model_start = time.time()

        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_validation)

        metrics = calculate_metrics(
            y_validation,
            predictions
        )

        elapsed = time.time() - model_start

        results.append({
            "Model": model_name,
            **metrics,
            "Training_Time_Seconds": elapsed
        })

        print("MAE:", round(metrics["MAE"], 4))
        print("RMSE:", round(metrics["RMSE"], 4))
        print("WAPE:", round(metrics["WAPE"], 4), "%")
        print("R2:", round(metrics["R2"], 4))
        print("Time:", round(elapsed, 2), "seconds")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "WAPE"
    ).reset_index(drop=True)

    best_model_name = results_df.iloc[0]["Model"]

    print("\n========== MODEL COMPARISON RESULTS ==========")

    print(results_df.to_string(index=False))

    print("\nBEST WASTE MODEL:", best_model_name)

    print(
        "BEST VALIDATION WAPE:",
        round(results_df.iloc[0]["WAPE"], 4),
        "%"
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(OUTPUT_PATH, index=False)

    print("\nComparison saved:", OUTPUT_PATH)

    print("Testing records reserved:", len(test_df))

    print(
        "\nTotal execution time:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("\nFAST WASTE MODEL COMPARISON COMPLETED")

    return best_model_name, results_df


if __name__ == "__main__":
    run_comparison()
