
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)


# =====================================================
# PROJECT PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(BASE_DIR))

from utils.data_loader import load_dataset


OUTPUT_PATH = (
    BASE_DIR
    / "outputs"
    / "reports"
    / "stock_risk_model_comparison.csv"
)

TARGET = "future_stockout_7_days"


# =====================================================
# FEATURES
# =====================================================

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


# =====================================================
# PREPROCESSOR
# =====================================================

def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])


# =====================================================
# CLASSIFICATION METRICS
# =====================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "PR_AUC": average_precision_score(
            y_true, probabilities
        )
    }

    metrics["ROC_AUC"] = (
        roc_auc_score(y_true, probabilities)
        if len(np.unique(y_true)) == 2
        else np.nan
    )

    return {
        key: round(float(value), 4)
        for key, value in metrics.items()
    }


# =====================================================
# THRESHOLD SELECTION
# =====================================================

def find_best_threshold(y_true, probabilities):

    thresholds = np.arange(0.10, 0.91, 0.05)

    best_threshold = 0.5
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        score = f1_score(
            y_true,
            predictions,
            zero_division=0
        )

        if score > best_f1:

            best_f1 = score
            best_threshold = threshold

    return float(best_threshold)


# =====================================================
# MODELS
# =====================================================

def get_stock_models(y_train):

    positive_count = int((y_train == 1).sum())
    negative_count = int((y_train == 0).sum())

    if positive_count == 0:
        raise ValueError(
            "No positive stockout records in training data."
        )

    weight_ratio = negative_count / positive_count

    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )
    }

    try:

        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=weight_ratio,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        )

    except ImportError:

        print("XGBoost unavailable. Skipping.")

    return models


# =====================================================
# CREATE FUTURE STOCKOUT TARGET
# =====================================================

def create_target(df):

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
    ).copy()

    if not df["stockout_flag"].isin([0, 1]).all():
        raise ValueError(
            "stockout_flag must contain only 0 and 1."
        )

    df["stockout_flag"] = df["stockout_flag"].astype(int)

    df = df.sort_values(
        ["product_id", "store_id", "date"]
    ).reset_index(drop=True)

    grouped = df.groupby(
        ["product_id", "store_id"],
        sort=False
    )["stockout_flag"]

    future_columns = []

    for step in range(1, 8):

        column = f"future_{step}"

        df[column] = grouped.shift(-step)

        future_columns.append(column)

    df = df.dropna(
        subset=future_columns
    ).copy()

    df[TARGET] = (
        df[future_columns]
        .max(axis=1)
        .astype(int)
    )

    return df.drop(columns=future_columns)


# =====================================================
# CHRONOLOGICAL SPLIT
# =====================================================

def split_data(df):

    dates = sorted(df["date"].unique())

    if len(dates) < 10:
        raise ValueError(
            "Not enough unique dates for splitting."
        )

    train_end = int(len(dates) * 0.64)
    validation_end = int(len(dates) * 0.80)

    train_dates = dates[:train_end]
    validation_dates = dates[train_end:validation_end]

    train_df = df[
        df["date"].isin(train_dates)
    ].copy()

    validation_df = df[
        df["date"].isin(validation_dates)
    ].copy()

    test_df = df[
        df["date"].isin(dates[validation_end:])
    ].copy()

    return train_df, validation_df, test_df


# =====================================================
# MODEL COMPARISON
# =====================================================

def compare_stock_models():

    print("\n========== STOCK RISK COMPARISON ==========")

    # Load features directly from PostgreSQL
    df = load_dataset(
        source="postgresql",
        table_name="retail_features",
        show_summary=False
    )

    print("\nDataset loaded from PostgreSQL.")

    required_columns = (
        ["date", "product_id", "store_id", "stockout_flag"]
        + NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = create_target(df)

    print("\nDataset shape:", df.shape)

    print("\nTarget distribution:")
    print(df[TARGET].value_counts())

    train_df, validation_df, test_df = split_data(df)

    X_train = train_df[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]

    y_train = train_df[TARGET]

    X_validation = validation_df[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ]

    y_validation = validation_df[TARGET]

    print("\nTraining records:", len(train_df))
    print("Validation records:", len(validation_df))
    print("Test records reserved:", len(test_df))

    print("\nTraining classes:")
    print(y_train.value_counts())

    print("\nValidation classes:")
    print(y_validation.value_counts())

    if y_train.nunique() != 2:
        raise ValueError(
            "Training data must contain both classes."
        )

    if y_validation.nunique() != 2:
        raise ValueError(
            "Validation data must contain both classes."
        )

    models = get_stock_models(y_train)

    results = []

    preprocessor = create_preprocessor()

    for name, classifier in models.items():

        print(f"\nTraining comparison model: {name}")

        start_time = time.time()

        try:

            pipeline = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("classifier", clone(classifier))
            ])

            pipeline.fit(X_train, y_train)

            probabilities = pipeline.predict_proba(
                X_validation
            )[:, 1]

            threshold = find_best_threshold(
                y_validation,
                probabilities
            )

            metrics = calculate_metrics(
                y_validation,
                probabilities,
                threshold
            )

            elapsed = round(
                time.time() - start_time, 2
            )

            results.append({
                "Model": name,
                **metrics,
                "Threshold": round(threshold, 2),
                "Training_Time_Seconds": elapsed
            })

            print("PR-AUC:", metrics["PR_AUC"])
            print("F1:", metrics["F1"])
            print("Recall:", metrics["Recall"])
            print("Precision:", metrics["Precision"])
            print("Time:", elapsed, "seconds")

        except Exception as error:

            print(f"{name} failed: {error}")

    if not results:
        raise RuntimeError(
            "No models completed comparison."
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["PR_AUC", "F1"],
        ascending=[False, False]
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    best = results_df.iloc[0]

    print("\n========== FINAL COMPARISON ==========")

    print(results_df.to_string(index=False))

    print("\nBEST MODEL:", best["Model"])
    print("BEST PR-AUC:", best["PR_AUC"])
    print("BEST F1:", best["F1"])
    print("BEST THRESHOLD:", best["Threshold"])

    print("\nComparison saved:", OUTPUT_PATH)

    print("\nFinal model was NOT trained or saved.")

    return best["Model"], best["Threshold"], results_df


# =====================================================
# DIRECT EXECUTION
# =====================================================

if __name__ == "__main__":

    compare_stock_models()
