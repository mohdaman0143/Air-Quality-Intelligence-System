# Database connection code


import os
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Project root
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

DATABASE_URL = os.getenv("DATABASE_URL")

# File paths
LOCATION_FILE = ROOT / "data/raw/openaq_locations.csv"

CLEAN_FILE = ROOT / "data/processed/clean_measurements.csv"

DAILY_FILE = ROOT / "data/processed/daily_measurements.csv"

SCHEMA_FILE = ROOT / "sql/schema.sql"


def main():

    if not DATABASE_URL:
        print("ERROR: DATABASE_URL not found in .env")
        return

    for file in [
        LOCATION_FILE,
        CLEAN_FILE,
        DAILY_FILE,
        SCHEMA_FILE
    ]:

        if not file.exists():
            print(f"ERROR: File not found: {file}")
            return

    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True
    )

    try:

        # Test database connection
        with engine.connect() as conn:

            version = conn.execute(
                text("SELECT version()")
            ).scalar()

            print("Database connected successfully!")
            print(version)

        # Load CSV datasets
        print("\nLoading CSV datasets...")

        locations = pd.read_csv(LOCATION_FILE)
        clean = pd.read_csv(CLEAN_FILE)
        daily = pd.read_csv(DAILY_FILE)

        if clean.empty or daily.empty:
            raise ValueError("Cleaned dataset is empty.")

        # Prepare monitoring stations table
        stations = locations[
            [
                "id",
                "name",
                "matched_city",
                "coordinates.latitude",
                "coordinates.longitude"
            ]
        ].copy()

        stations = stations.rename(
            columns={
                "id": "station_id",
                "name": "station_name",
                "matched_city": "city",
                "coordinates.latitude": "latitude",
                "coordinates.longitude": "longitude"
            }
        )

        stations["station_name"] = (
            stations["station_name"]
            .fillna("Unknown Station")
        )

        stations = stations.drop_duplicates(
            subset=["station_id"]
        )

        # Prepare pollutant measurements
        measurements = clean[
            [
                "station_id",
                "sensor_id",
                "date",
                "parameter",
                "value",
                "unit",
                "percent_coverage"
            ]
        ].copy()

        measurements["date"] = pd.to_datetime(
            measurements["date"]
        ).dt.date

        # Prepare daily measurements
        daily = daily[
            [
                "station_id",
                "date",
                "pm25",
                "sensor_count",
                "mean_coverage"
            ]
        ].copy()

        daily["date"] = pd.to_datetime(
            daily["date"]
        ).dt.date

        # Validate station IDs
        known_ids = set(stations["station_id"])

        required_ids = (
            set(measurements["station_id"])
            | set(daily["station_id"])
        )

        if not required_ids.issubset(known_ids):
            raise ValueError(
                "Some station IDs are missing "
                "from the location dataset."
            )

        # Create tables and import data
        with engine.begin() as conn:

            print("\nCreating database tables...")

            schema = SCHEMA_FILE.read_text(
                encoding="utf-8"
            )

            for statement in schema.split(";"):

                if statement.strip():
                    conn.execute(text(statement))

            print("Tables created successfully!")

            # Refresh project tables
            # Prevent duplicate data on reruns
            conn.execute(
                text("""
                    TRUNCATE TABLE
                        daily_measurements,
                        pollutant_measurements,
                        monitoring_stations
                    RESTART IDENTITY
                """)
            )

            print("\nImporting monitoring stations...")

            stations.to_sql(
                "monitoring_stations",
                conn,
                if_exists="append",
                index=False,
                chunksize=1000,
                method="multi"
            )

            print("Importing pollutant measurements...")

            measurements.to_sql(
                "pollutant_measurements",
                conn,
                if_exists="append",
                index=False,
                chunksize=1000,
                method="multi"
            )

            print("Importing daily measurements...")

            daily.to_sql(
                "daily_measurements",
                conn,
                if_exists="append",
                index=False,
                chunksize=1000,
                method="multi"
            )

        # Verify imported records
        print("\n" + "=" * 50)
        print("DATABASE IMPORT COMPLETED")
        print("=" * 50)

        with engine.connect() as conn:

            tables = [
                "monitoring_stations",
                "pollutant_measurements",
                "daily_measurements"
            ]

            for table in tables:

                count = conn.execute(
                    text(f"SELECT COUNT(*) FROM {table}")
                ).scalar()

                print(f"{table}: {count} records")

        print("\nAll data imported successfully!")

    except Exception as error:

        print("\nDATABASE ERROR:")
        print(error)

        raise

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
