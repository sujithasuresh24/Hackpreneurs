import psycopg2

from config.settings import DB_CONFIG, validate_db_config


def get_connection():
    validate_db_config()

    try:
        connection = psycopg2.connect(**DB_CONFIG)
        return connection

    except psycopg2.Error as error:
        print("PostgreSQL connection failed:", error)
        raise


def test_connection():
    connection = None

    try:
        connection = get_connection()

        cursor = connection.cursor()
        cursor.execute("SELECT current_database(), version()")

        result = cursor.fetchone()

        print("\n========== POSTGRESQL CONNECTED ==========")
        print("Database:", result[0])
        print("Version:", result[1].split(",")[0])

        cursor.close()

    except Exception as error:
        print("Database test failed:", error)

    finally:
        if connection:
            connection.close()


if __name__ == "__main__":
    test_connection()