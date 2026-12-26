
import pandas as pd
import numpy as np
from pathlib import Path
import sys

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset


def chronological_split(
    df,
    date_column="date",
    target_column="units_sold",
    train_ratio=0.80
):
    df = df.copy()

    df[date_column] = pd.to_datetime(
        df[date_column],
        errors="coerce"
    )

    df = df.dropna(subset=[date_column])

    missing_targets = df[target_column].isna().sum()

    unique_dates = sorted(df[date_column].unique())

    split_index = int(len(unique_dates) * train_ratio)

    if split_index >= len(unique_dates):
        raise ValueError(
            "Not enough unique dates for chronological splitting."
        )

    split_date = unique_dates[split_index]

    valid_df = df.dropna(
        subset=[target_column]
    ).copy()

    train_df = valid_df[
        valid_df[date_column] < split_date
    ].copy()

    test_df = valid_df[
        valid_df[date_column] >= split_date
    ].copy()

    print("\n========== CHRONOLOGICAL DATA SPLIT ==========")

    print("Total dates:", len(unique_dates))
    print("Training begins:", unique_dates[0])
    print("Training ends:", train_df[date_column].max())
    print("Testing begins:", test_df[date_column].min())
    print("Testing ends:", test_df[date_column].max())

    print("\n========== RECORD COUNTS ==========")

    print("Training records:", len(train_df))
    print("Testing records:", len(test_df))
    print("Missing target records excluded:", missing_targets)

    print(
        "\nTraining target missing:",
        train_df[target_column].isna().sum()
    )

    print(
        "Testing target missing:",
        test_df[target_column].isna().sum()
    )

    return train_df, test_df


def evaluate_model(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_true, y_pred)
    )

    r2 = r2_score(y_true, y_pred)

    total_actual = np.abs(y_true).sum()

    wape = (
        np.abs(y_true - y_pred).sum() / total_actual * 100
        if total_actual != 0
        else np.nan
    )

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "WAPE": round(wape, 2)
    }


if __name__ == "__main__":

    print("\nLoading retail_features from PostgreSQL...")

    df = load_dataset(
        source="postgresql",
        table_name="retail_features",
        show_summary=False
    )

    print("\nLoaded dataset shape:", df.shape)

    train_df, test_df = chronological_split(df)

    print("\n========== SPLIT COMPLETED ==========")

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)
