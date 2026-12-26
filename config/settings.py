import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_FILE = BASE_DIR / ".env"
load_dotenv(ENV_FILE)

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
}

def validate_db_config():
    required = ["dbname", "user", "password", "host", "port"]

    missing = [
        key for key in required
        if not DB_CONFIG.get(key)
    ]

    if missing:
        raise ValueError(
            f"Missing database configuration: {missing}"
        )