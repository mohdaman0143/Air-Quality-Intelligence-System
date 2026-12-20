
from pathlib import Path

import pandas as pd

from sqlalchemy import text
from cloud_database import get_cloud_engine

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"

TABLES = {

    "data_drift":
        REPORT_DIR / "data_drift_report_v2.csv",

    "model_monitoring":
        REPORT_DIR / "model_monitoring_v2.csv",

    "monitoring_summary":
        REPORT_DIR / "monitoring_summary_v2.csv"

}

# ==========================================
# LOAD MONITORING REPORTS
# ==========================================

def load_reports():

    datasets = {}

    for table_name, file_path in TABLES.items():

        if not file_path.exists():

            raise FileNotFoundError(
                f"Missing report: {file_path.name}"
            )

        df = pd.read_csv(file_path)

        if df.empty:

            raise ValueError(
                f"Empty report: {file_path.name}"
            )

        for column in [
            "evaluation_start",
            "evaluation_end",
            "latest_observation"
        ]:

            if column in df.columns:

                df[column] = pd.to_datetime(
                    df[column],
                    errors="raise"
                ).dt.date

        if "monitoring_time" in df.columns:

            df["monitoring_time"] = pd.to_datetime(
                df["monitoring_time"],
                utc=True,
                errors="raise"
            )

        datasets[table_name] = df

    return datasets


# ==========================================
# UPLOAD MONITORING REPORTS
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("CLOUD MODEL MONITORING")
    print("=" * 65)

    datasets = load_reports()

    engine = get_cloud_engine()

    total_records = 0

    try:

        with engine.begin() as connection:

            for table_name, df in datasets.items():

                print(f"\nUploading: {table_name}")

                df.to_sql(
                    name=table_name,
                    con=connection,
                    schema="public",
                    if_exists="replace",
                    index=False,
                    chunksize=500
                )

                count = connection.execute(

                    text(
                        f'SELECT COUNT(*) '
                        f'FROM public."{table_name}"'
                    )

                ).scalar()

                if count != len(df):

                    raise RuntimeError(
                        f"Row mismatch: {table_name}"
                    )

                total_records += count

                print(f"Records: {count}")
                print("Status: SUCCESS")

            connection.execute(

                text("""

                    INSERT INTO pipeline_logs (
                        pipeline_name,
                        status,
                        records_processed,
                        message
                    )

                    VALUES (
                        :name,
                        :status,
                        :records,
                        :message
                    )

                """),

                {
                    "name": "model_monitoring",
                    "status": "SUCCESS",
                    "records": total_records,
                    "message": "Monitoring reports uploaded"
                }

            )

        print("\n" + "=" * 65)
        print("CLOUD MONITORING UPLOAD SUCCESSFUL")
        print("=" * 65)

        print(f"Tables Uploaded: {len(datasets)}")
        print(f"Total Records: {total_records}")

    except Exception as error:

        print("Monitoring upload failed.")
        print(f"Error Type: {type(error).__name__}")

        raise SystemExit(1) from None

    finally:

        engine.dispose()


if __name__ == "__main__":
    main()
