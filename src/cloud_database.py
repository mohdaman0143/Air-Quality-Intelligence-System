
from pathlib import Path
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


# ==========================================
# CREATE CLOUD DATABASE ENGINE
# ==========================================

def get_cloud_engine():

    database_url = os.getenv("CLOUD_DATABASE_URL")

    if not database_url:
        raise ValueError(
            "CLOUD_DATABASE_URL not found in .env file."
        )

    engine = create_engine(
        database_url,
        pool_pre_ping=True,
        pool_recycle=300,
        connect_args={
            "connect_timeout": 30
        }
    )

    return engine


# ==========================================
# TEST DATABASE CONNECTION
# ==========================================

def test_connection():

    engine = get_cloud_engine()

    try:

        with engine.connect() as connection:

            database = connection.execute(
                text("SELECT current_database()")
            ).scalar()

            version = connection.execute(
                text("SHOW server_version")
            ).scalar()

            tables = connection.execute(
                text("""
                    SELECT COUNT(*)
                    FROM information_schema.tables
                    WHERE table_schema = 'public'
                    AND table_type = 'BASE TABLE'
                """)
            ).scalar()

            print("=" * 60)
            print("CLOUD POSTGRESQL CONNECTION SUCCESSFUL")
            print("=" * 60)

            print(f"Database Name: {database}")
            print(f"PostgreSQL Version: {version}")
            print(f"Existing Tables: {tables}")
            print("Connection Status: Connected")

            print("=" * 60)

    except SQLAlchemyError as error:

        print("Cloud database connection failed.")
        print(f"Error Type: {type(error).__name__}")

        print(
            "Check connection string, internet "
            "connection and database configuration."
        )

        raise SystemExit(1) from None

    finally:

        engine.dispose()


if __name__ == "__main__":
    test_connection()
