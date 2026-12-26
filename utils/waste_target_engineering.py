
import sys
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset, get_db_engine

INPUT_TABLE = "retail_features"

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "retail_future_waste.csv"
)


def create_future_waste_target():

    print("\n========== FUTURE WASTE TARGET ENGINEERING ==========")

    # --------------------------------------------------
    # 1. LOAD DATASET FROM POSTGRESQL
    # --------------------------------------------------

    df = load_dataset(
        source="postgresql",
        table_name=INPUT_TABLE,
        show_summary=False
    )

    print("Input loaded from PostgreSQL:", INPUT_TABLE)

    required_columns = [
        "date",
        "product_id",
        "store_id",
        "waste_units"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df["waste_units"] = pd.to_numeric(
        df["waste_units"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "date",
            "product_id",
            "store_id",
            "waste_units"
        ]
    ).copy()

    df = df.sort_values(
        ["product_id", "store_id", "date"]
    ).reset_index(drop=True)

    # --------------------------------------------------
    # 2. CHECK DUPLICATES
    # --------------------------------------------------

    duplicates = df.duplicated(
        subset=[
            "product_id",
            "store_id",
            "date"
        ]
    ).sum()

    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates} duplicate product-store-date records. "
            "Resolve duplicates before continuing."
        )

    print("Input records:", len(df))

    print(
        "Product-store combinations:",
        df.groupby(
            ["product_id", "store_id"]
        ).ngroups
    )

    # --------------------------------------------------
    # 3. CREATE HISTORICAL WASTE FEATURES
    # --------------------------------------------------

    print("\nCreating historical waste features...")

    history_group = df.groupby(
        ["product_id", "store_id"],
        sort=False
    )["waste_units"]

    for lag in [1, 7, 14, 30]:

        df[f"waste_lag_{lag}"] = (
            history_group.shift(lag)
        )

    df["waste_rolling_mean_7"] = (
        history_group.transform(
            lambda s: s.shift(1).rolling(
                window=7,
                min_periods=7
            ).mean()
        )
    )

    df["waste_rolling_mean_30"] = (
        history_group.transform(
            lambda s: s.shift(1).rolling(
                window=30,
                min_periods=30
            ).mean()
        )
    )

    print("Historical waste features created: 6")

    # --------------------------------------------------
    # 4. CREATE FUTURE 7-DAY WASTE TARGET
    # --------------------------------------------------

    print("\nCreating future 7-day waste target...")

    grouped = df.groupby(
        ["product_id", "store_id"],
        sort=False
    )

    future_targets = pd.DataFrame(
        index=df.index
    )

    for day in range(1, 8):

        future_date = grouped["date"].shift(-day)

        future_waste = grouped["waste_units"].shift(-day)

        expected_date = (
            df["date"] + pd.Timedelta(days=day)
        )

        valid_date = future_date.eq(expected_date)

        future_targets[f"waste_day_{day}"] = (
            future_waste.where(valid_date)
        )

    df["future_waste_7_days"] = (
        future_targets.sum(
            axis=1,
            min_count=7
        )
    )

    # --------------------------------------------------
    # 5. REMOVE INCOMPLETE FUTURE TARGET RECORDS
    # --------------------------------------------------

    valid_records = (
        df["future_waste_7_days"].notna().sum()
    )

    removed_records = (
        len(df) - valid_records
    )

    df = df.dropna(
        subset=["future_waste_7_days"]
    ).copy()

    df["future_waste_7_days"] = (
        df["future_waste_7_days"].clip(lower=0)
    )

    # --------------------------------------------------
    # 6. SAVE CSV BACKUP
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCSV backup saved:", OUTPUT_PATH)

    # --------------------------------------------------
    # 7. SAVE DATASET TO POSTGRESQL
    # --------------------------------------------------

    print("\nSaving future waste data to PostgreSQL...")

    engine = get_db_engine()

    df.to_sql(
        name="future_waste",
        con=engine,
        if_exists="replace",
        index=False,
        method=None,
        chunksize=5000
    )

    print("PostgreSQL table updated: future_waste")

    # --------------------------------------------------
    # 8. DISPLAY RESULTS
    # --------------------------------------------------

    print("\n========== TARGET SUMMARY ==========")

    print("Valid records:", valid_records)

    print(
        "Records without complete future 7 days:",
        removed_records
    )

    print("Final dataset shape:", df.shape)

    print("\nHistorical feature missing values:")

    historical_columns = [
        "waste_lag_1",
        "waste_lag_7",
        "waste_lag_14",
        "waste_lag_30",
        "waste_rolling_mean_7",
        "waste_rolling_mean_30"
    ]

    print(
        df[historical_columns]
        .isna()
        .sum()
        .to_string()
    )

    print("\nFuture waste target statistics:")

    print(
        df["future_waste_7_days"].describe()
    )

    print("\nSample records:")

    sample_columns = [
        "date",
        "product_id",
        "store_id",
        "waste_units",
        "waste_lag_1",
        "waste_rolling_mean_7",
        "future_waste_7_days"
    ]

    print(
        df[sample_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nTotal columns:", len(df.columns))

    print("CSV backup:", OUTPUT_PATH)

    print("PostgreSQL table: future_waste")

    print(
        "\nFUTURE WASTE TARGET ENGINEERING COMPLETED"
    )


if __name__ == "__main__":
    create_future_waste_target()
