
import pandas as pd
from pathlib import Path
from psycopg2 import sql

from utils.db_connection import get_connection


BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS = {
    "raw_sales": BASE_DIR / "data/raw/retail_master_sales.csv",
    "cleaned_sales": BASE_DIR / "data/processed/retail_cleaned.csv",
    "retail_features": BASE_DIR / "data/processed/retail_features.csv",
    "future_waste": BASE_DIR / "data/processed/retail_future_waste.csv",
}


def get_postgres_type(column, dtype):

    if column == "date":
        return "DATE"

    if pd.api.types.is_integer_dtype(dtype):
        return "BIGINT"

    if pd.api.types.is_float_dtype(dtype):
        return "DOUBLE PRECISION"

    return "TEXT"


def import_dataset(cursor, table_name, csv_path):

    print(f"\nImporting: {table_name}")

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path, nrows=1000)

    columns = list(df.columns)

    column_definitions = []

    for column in columns:
        data_type = get_postgres_type(
            column, df[column].dtype
        )

        column_definitions.append(
            sql.SQL("{} {}").format(
                sql.Identifier(column),
                sql.SQL(data_type)
            )
        )

    create_query = sql.SQL(
        "CREATE TABLE IF NOT EXISTS {} ({})"
    ).format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(column_definitions)
    )

    cursor.execute(create_query)

    # Replace previous imported records on rerun.
    cursor.execute(
        sql.SQL("TRUNCATE TABLE {}").format(
            sql.Identifier(table_name)
        )
    )

    copy_query = sql.SQL(
        "COPY {} ({}) FROM STDIN WITH (FORMAT CSV, HEADER TRUE, NULL '')"
    ).format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(
            sql.Identifier(col) for col in columns
        )
    )

    with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
        cursor.copy_expert(copy_query.as_string(cursor), file)

    cursor.execute(
        sql.SQL("SELECT COUNT(*) FROM {}").format(
            sql.Identifier(table_name)
        )
    )

    count = cursor.fetchone()[0]

    print("Imported records:", count)


def main():

    connection = get_connection()

    try:
        cursor = connection.cursor()

        for table_name, csv_path in DATASETS.items():
            import_dataset(
                cursor,
                table_name,
                csv_path
            )

        connection.commit()

        print("\n========== IMPORT COMPLETED ==========")

        cursor.close()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    main()
