
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from sqlalchemy import text

from cloud_database import get_cloud_engine

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_FILE = (
    ROOT / "reports/cloud_migration_report.csv"
)

REPORT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# DATABASE TABLE CONFIGURATION
# ==========================================

TABLES = {

    "monitoring_stations":
        ROOT / "data/raw/openaq_locations.csv",

    "daily_measurements":
        ROOT / "data/processed/daily_measurements.csv",

    "weather_history":
        ROOT / "data/processed/clean_weather.csv",

    "pollution_weather":
        ROOT / "data/processed/pollution_weather_merged.csv",

    "ml_features":
        ROOT / "data/processed/features_v2.csv",

    "pm25_predictions":
        ROOT / "reports/next_day_predictions_v2.csv",

    "model_performance":
        ROOT / "reports/optimized_model_metrics_v2.csv"

}

DATE_COLUMNS = [

    "date",
    "target_date",
    "prediction_date",
    "last_observed_date"

]

# ==========================================
# LOAD AND VALIDATE CSV FILES
# ==========================================

def load_csv(file_path):

    if not file_path.exists():

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    if df.empty:

        raise ValueError(
            f"Empty dataset: {file_path.name}"
        )

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    if df.columns.duplicated().any():

        raise ValueError(
            f"Duplicate columns: {file_path.name}"
        )

    for column in DATE_COLUMNS:

        if column in df.columns:

            df[column] = pd.to_datetime(
                df[column],
                errors="raise"
            ).dt.date

    if "station_id" in df.columns:

        df["station_id"] = (
            df["station_id"].astype("string")
        )

    return df


# ==========================================
# CREATE PIPELINE LOG TABLE
# ==========================================

def create_log_table(connection):

    connection.execute(text("""

        CREATE TABLE IF NOT EXISTS pipeline_logs (

            log_id BIGSERIAL PRIMARY KEY,

            pipeline_name VARCHAR(150),

            status VARCHAR(30),

            records_processed BIGINT,

            message TEXT,

            created_at TIMESTAMPTZ
                DEFAULT CURRENT_TIMESTAMP

        )

    """))


# ==========================================
# UPLOAD DATA TO CLOUD DATABASE
# ==========================================

def upload_table(connection, table_name, df):

    print("\n" + "-" * 60)

    print(f"Uploading: {table_name}")
    print(f"CSV Records: {len(df)}")

    # Replace the existing dataset snapshot.
    # This runs inside a database transaction.

    df.to_sql(

        name=table_name,

        con=connection,

        schema="public",

        if_exists="replace",

        index=False,

        chunksize=500

    )

    database_count = connection.execute(

        text(
            f'SELECT COUNT(*) '
            f'FROM public."{table_name}"'
        )

    ).scalar()

    if database_count != len(df):

        raise RuntimeError(
            f"Row count mismatch: {table_name}"
        )

    print(f"Database Records: {database_count}")
    print("Status: SUCCESS")

    return {

        "table_name": table_name,

        "csv_records": len(df),

        "database_records": database_count,

        "status": "SUCCESS"

    }


# ==========================================
# CREATE DATABASE INDEXES
# ==========================================

def create_indexes(connection, datasets):

    print("\nCreating database indexes...")

    index_config = {

        "daily_measurements": [
            ["city", "date"],
            ["station_id", "date"]
        ],

        "weather_history": [
            ["city", "date"]
        ],

        "pollution_weather": [
            ["city", "date"],
            ["station_id", "date"]
        ],

        "ml_features": [
            ["station_id", "target_date"]
        ],

        "pm25_predictions": [
            ["city", "prediction_date"],
            ["station_id", "prediction_date"]
        ]

    }

    for table_name, column_groups in index_config.items():

        for columns in column_groups:

            if not all(
                col in datasets[table_name].columns
                for col in columns
            ):

                raise ValueError(
                    f"Missing index columns: {table_name}"
                )

            index_name = (
                f"idx_{table_name}_"
                + "_".join(columns)
            )

            column_names = ", ".join(
                f'"{col}"' for col in columns
            )

            connection.execute(text(

                f'CREATE INDEX IF NOT EXISTS '
                f'"{index_name}" '
                f'ON public."{table_name}" '
                f'({column_names})'

            ))

            print(f"Created: {index_name}")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("CLOUD POSTGRESQL DATA MIGRATION")
    print("=" * 65)

    # Validate all input files before uploading.

    datasets = {

        table_name: load_csv(file_path)

        for table_name, file_path in TABLES.items()

    }

    engine = get_cloud_engine()

    results = []

    try:

        # One transaction for all dataset uploads.
        # If an upload fails, changes are rolled back.

        with engine.begin() as connection:

            create_log_table(connection)

            for table_name, df in datasets.items():

                result = upload_table(
                    connection,
                    table_name,
                    df
                )

                results.append(result)

            create_indexes(
                connection,
                datasets
            )

            total_records = sum(
                row["database_records"]
                for row in results
            )

            connection.execute(

                text("""

                    INSERT INTO pipeline_logs (

                        pipeline_name,
                        status,
                        records_processed,
                        message

                    )

                    VALUES (

                        :pipeline_name,
                        :status,
                        :records_processed,
                        :message

                    )

                """),

                {

                    "pipeline_name": "cloud_data_migration",

                    "status": "SUCCESS",

                    "records_processed": total_records,

                    "message": "All datasets uploaded"

                }

            )

        report = pd.DataFrame(results)

        report["migration_time"] = (
            datetime.now(timezone.utc).isoformat()
        )

        report.to_csv(
            REPORT_FILE,
            index=False
        )

        print("\n" + "=" * 65)
        print("CLOUD DATA MIGRATION COMPLETED")
        print("=" * 65)

        print(report.to_string(index=False))

        print(f"\nDataset Tables: {len(results)}")
        print("Pipeline Log Table: 1")
        print(f"Total Tables Created: {len(results) + 1}")
        print(f"Total Dataset Records: {total_records}")

        print(f"\nReport Saved: {REPORT_FILE}")

    except Exception as error:

        print("\nMIGRATION FAILED")

        print(f"Error Type: {type(error).__name__}")

        print(
            "Check database connection, CSV files "
            "and cloud storage limits."
        )

        raise SystemExit(1) from None

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
