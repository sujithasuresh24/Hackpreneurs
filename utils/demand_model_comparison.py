
import time
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    denominator = np.sum(np.abs(y_true))
    wape = (
        np.sum(np.abs(y_true - y_pred)) / denominator * 100
        if denominator != 0 else np.nan
    )

    r2 = r2_score(y_true, y_pred)

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "WAPE": round(wape, 4),
        "R2": round(r2, 4)
    }


def get_demand_models():
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=20,
            max_depth=10,
            min_samples_leaf=10,
            max_features=0.5,
            n_jobs=-1,
            random_state=42
        ),

        "Linear Regression": LinearRegression(),

        "Ridge": Ridge(alpha=1.0),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=15,
            min_samples_leaf=10,
            random_state=42
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=20,
            max_depth=10,
            min_samples_leaf=10,
            max_features=0.5,
            n_jobs=-1,
            random_state=42
        ),

        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.08,
            max_leaf_nodes=31,
            random_state=42
        )
    }

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=42
        )
    except ImportError:
        print("XGBoost unavailable")

    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            verbosity=-1,
            random_state=42
        )
    except ImportError:
        print("LightGBM unavailable")

    try:
        from catboost import CatBoostRegressor

        models["CatBoost"] = CatBoostRegressor(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            verbose=False,
            random_seed=42,
            allow_writing_files=False
        )
    except ImportError:
        print("CatBoost unavailable")

    return models


def compare_demand_models(
    X_train,
    y_train,
    X_validation,
    y_validation,
    output_path="outputs/reports/demand_model_comparison.csv"
):
    print("\n========== DEMAND MODEL COMPARISON ==========")

    results = []
    trained_models = {}

    models = get_demand_models()

    for name, model in models.items():

        print(f"\nTraining: {name}")

        start_time = time.time()

        try:
            current_model = clone(model)
            current_model.fit(X_train, y_train)

            predictions = current_model.predict(X_validation)

            metrics = calculate_metrics(
                y_validation,
                predictions
            )

            training_time = round(time.time() - start_time, 2)

            results.append({
                "Model": name,
                **metrics,
                "Training_Time_Seconds": training_time
            })

            trained_models[name] = current_model

            print("WAPE:", metrics["WAPE"], "%")
            print("R2:", metrics["R2"])
            print("Time:", training_time, "seconds")

        except Exception as error:
            print(f"{name} failed: {error}")

    if not results:
        raise RuntimeError("No demand models trained successfully.")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="WAPE",
        ascending=True
    ).reset_index(drop=True)

    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    results_df.to_csv(output_path, index=False)

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]

    print("\n========== MODEL COMPARISON RESULTS ==========")
    print(results_df.to_string(index=False))

    print("\nBEST DEMAND MODEL:", best_model_name)
    print("BEST VALIDATION WAPE:",
          results_df.iloc[0]["WAPE"], "%")

    print("\nComparison saved:", output_path)

    return best_model_name, best_model, results_df
