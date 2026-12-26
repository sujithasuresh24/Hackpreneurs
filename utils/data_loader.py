
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from config.settings import DB_CONFIG


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "retail_master_sales.csv"

ALLOWED_TABLES = {
    "raw_sales",
    "cleaned_sales",
    "retail_features",
    "future_waste"
}


def get_db_engine():

    connection_url = URL.create(
        drivername="postgresql+psycopg2",
        username=DB_CONFIG["user"],
        password=DB_CONFIG["password"],
        host=DB_CONFIG["host"],
        port=int(DB_CONFIG["port"]),
        database=DB_CONFIG["dbname"]
    )

    engine = create_engine(
        connection_url,
        pool_pre_ping=True
    )

    return engine


def load_from_postgresql(table_name="cleaned_sales"):

    if table_name not in ALLOWED_TABLES:
        raise ValueError(f"Invalid table: {table_name}")

    engine = get_db_engine()

    try:
        query = text(f'SELECT * FROM "{table_name}"')

        df = pd.read_sql_query(query, engine)

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])

        print("\n========== POSTGRESQL DATASET LOADED ==========")
        print("Source: PostgreSQL")
        print("Table:", table_name)
        print("Shape:", df.shape)

        return df

    finally:
        engine.dispose()


def load_from_csv():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    print("\n========== CSV DATASET LOADED ==========")
    print("Source: CSV")
    print("File:", DATA_PATH)
    print("Shape:", df.shape)

    return df


def print_dataset_summary(df):

    print("\n========== COLUMN NAMES ==========")
    print(df.columns.tolist())

    print("\n========== DATA TYPES ==========")
    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DUPLICATE RECORDS ==========")
    print("Duplicates:", df.duplicated().sum())

    print("\n========== DATASET SUMMARY ==========")
    print(df.describe(include="all").T)


def load_dataset(
    source="csv",
    table_name="cleaned_sales",
    show_summary=True
):

    if source == "postgresql":
        df = load_from_postgresql(table_name)

    elif source == "csv":
        df = load_from_csv()

    else:
        raise ValueError(
            "Source must be 'csv' or 'postgresql'"
        )

    if show_summary:
        print_dataset_summary(df)

    return df


if __name__ == "__main__":

    df = load_dataset(source="csv")

    # PostgreSQL:
    # df = load_dataset(
    #     source="postgresql",
    #     table_name="cleaned_sales"
    # )
