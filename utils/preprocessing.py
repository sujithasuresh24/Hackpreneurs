
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_dataset, get_db_engine


OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "retail_cleaned.csv"
)


def preprocess_dataset(df):

    df = df.copy()

    print("\n========== PREPROCESSING STARTED ==========")

    # 1. Convert date column
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    invalid_dates = df["date"].isna().sum()

    df = df.dropna(subset=["date"])

    print("Invalid dates removed:", invalid_dates)

    # 2. Remove duplicate records
    original_records = len(df)

    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates()

    print("Duplicates removed:", duplicate_count)

    # 3. Handle missing brand values
    df["brand"] = df["brand"].fillna("Unknown")

    # 4. Handle numerical missing values
    numerical_columns = [
        "selling_price",
        "unit_cost",
        "current_stock",
        "pending_orders"
    ]

    for column in numerical_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        median_value = df[column].median()

        if pd.notna(median_value):
            df[column] = df[column].fillna(median_value)

    # 5. Save cleaned CSV backup
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nCSV backup saved:", OUTPUT_PATH)

    # 6. Save cleaned data to PostgreSQL
    print("\nSaving cleaned data to PostgreSQL...")

    engine = get_db_engine()

    try:

        df.to_sql(
            name="cleaned_sales",
            con=engine,
            if_exists="replace",
            index=False,
            method=None,
            chunksize=5000
        )

        print("PostgreSQL table updated: cleaned_sales")

    except Exception as error:

        print("\nPostgreSQL insertion failed:")
        print(error)

        raise

    finally:

        engine.dispose()

    # 7. Final summary
    print("\n========== PREPROCESSING COMPLETED ==========")

    print("Records before duplicate removal:", original_records)
    print("Duplicates removed:", duplicate_count)
    print("Final records:", len(df))
    print("Final shape:", df.shape)

    print("\nRemaining missing values:")
    print(df.isnull().sum())

    print("\nCSV saved:", OUTPUT_PATH)
    print("PostgreSQL table: cleaned_sales")

    return df


if __name__ == "__main__":

    # Load raw data from PostgreSQL
    raw_df = load_dataset(
        source="postgresql",
        table_name="raw_sales",
        show_summary=False
    )

    # Preprocess dataset
    cleaned_df = preprocess_dataset(raw_df)
