

import pandas as pd
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset, get_db_engine


PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "retail_features.csv"
)


def create_features(df):

    print("\n========== FEATURE ENGINEERING STARTED ==========")

    df = df.copy()

    # 1. CHECK MISSING DEMAND VALUES

    missing_demand = df["units_sold"].isna().sum()

    print("Missing units_sold values:", missing_demand)
    print("Records before feature engineering:", len(df))

    # 2. CONVERT DATE

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    invalid_dates = df["date"].isna().sum()

    df = df.dropna(subset=["date"]).copy()

    print("Invalid dates removed:", invalid_dates)

    # 3. SORT DATA

    df = df.sort_values(
        ["product_id", "store_id", "date"]
    ).reset_index(drop=True)

    group_columns = ["product_id", "store_id"]

    # 4. TIME FEATURES

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.day_of_week

    df["week_of_year"] = (
        df["date"].dt.isocalendar().week.astype(int)
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["quarter"] = df["date"].dt.quarter

    # 5. DEMAND LAG FEATURES

    grouped = df.groupby(
        group_columns,
        sort=False
    )["units_sold"]

    for lag in [1, 7, 14, 30]:

        df[f"demand_lag_{lag}"] = grouped.shift(lag)

    # 6. DEMAND ROLLING FEATURES
    # Uses previous observations only.

    for window in [7, 14, 30]:

        df[f"demand_rolling_mean_{window}_observations"] = (
            df.groupby(
                group_columns,
                sort=False
            )["units_sold"].transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=3
                ).mean()
            )
        )

        df[f"demand_rolling_std_{window}_observations"] = (
            df.groupby(
                group_columns,
                sort=False
            )["units_sold"].transform(
                lambda x: x.shift(1).rolling(
                    window=window,
                    min_periods=3
                ).std()
            )
        )

    # 7. INVENTORY FEATURES

    df["available_stock"] = (
        df["opening_stock"] + df["stock_received"]
    )

    df["stock_position"] = (
        df["current_stock"] + df["pending_orders"]
    )

    # 8. HISTORICAL DEMAND FEATURES

    df["previous_7_mean"] = (
        df["demand_rolling_mean_7_observations"]
    )

    df["previous_30_mean"] = (
        df["demand_rolling_mean_30_observations"]
    )

    df["demand_growth_7_vs_30"] = (
        df["previous_7_mean"] -
        df["previous_30_mean"]
    )

    df["demand_volatility_30"] = (
        df["demand_rolling_std_30_observations"]
    )

    # 9. STOCK COVERAGE FEATURE

    df["stock_cover_estimate"] = np.where(
        df["previous_7_mean"] > 0,
        df["current_stock"] / df["previous_7_mean"],
        np.nan
    )

    # 10. SAVE CSV BACKUP

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCSV backup saved:", OUTPUT_PATH)

    # 11. SAVE TO POSTGRESQL

    engine = get_db_engine()

    try:
        df.to_sql(
            name="retail_features",
            con=engine,
            if_exists="replace",
            index=False,
            method=None,
            chunksize=5000
        )

        print("PostgreSQL table updated: retail_features")

    finally:
        engine.dispose()

    # 12. DISPLAY RESULTS

    print("\n========== FEATURE ENGINEERING COMPLETED ==========")

    print("Dataset shape:", df.shape)
    print("Total columns:", len(df.columns))

    original_columns = [
        "date", "product_id", "store_id",
        "product_name", "category", "brand",
        "supplier_id", "units_sold", "price",
        "selling_price", "discount_percentage",
        "unit_cost", "promotion", "holiday_flag",
        "opening_stock", "stock_received",
        "current_stock", "pending_orders",
        "stockout_flag", "supplier_lead_time",
        "waste_units"
    ]

    new_features = [
        col for col in df.columns
        if col not in original_columns
    ]

    print("\nNew feature columns:")
    print(new_features)

    print("\nMissing values in new features:")

    print(
        df[new_features].isnull().sum().to_string()
    )

    print(
        "\nMissing units_sold after feature engineering:",
        df["units_sold"].isna().sum()
    )

    print("\nPostgreSQL table: retail_features")
    print("CSV backup:", OUTPUT_PATH)

    return df


if __name__ == "__main__":

    print("\nLoading cleaned_sales from PostgreSQL...")

    data = load_dataset(
        source="postgresql",
        table_name="cleaned_sales",
        show_summary=False
    )

    feature_data = create_features(data)
