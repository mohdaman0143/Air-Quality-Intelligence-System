# Data cleaning code

import pandas as pd
import numpy as np

from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/raw/pm25_daily_history.csv"

OUTPUT_DIR = ROOT / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "clean_measurements.csv"
DAILY_FILE = OUTPUT_DIR / "daily_measurements.csv"
REPORT_FILE = OUTPUT_DIR / "data_quality_report.csv"

MIN_COVERAGE = 75


def main():

    if not INPUT_FILE.exists():
        print("ERROR: Historical dataset not found.")
        return

    print("Loading raw dataset...")

    df = pd.read_csv(INPUT_FILE)

    original_rows = len(df)

    print("Original dataset shape:", df.shape)

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # Clean column names
    df.columns = df.columns.str.strip().str.lower()

    # Convert data types
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.normalize()

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df["percent_coverage"] = pd.to_numeric(
        df["percent_coverage"],
        errors="coerce"
    )

    # Replace infinite values
    df["value"] = df["value"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Standardize text columns
    df["city"] = df["city"].astype("string").str.strip()

    df["parameter"] = (
        df["parameter"]
        .astype("string")
        .str.lower()
        .str.strip()
        .str.replace(".", "", regex=False)
    )

    df["unit"] = (
        df["unit"]
        .astype("string")
        .str.strip()
        .str.replace("μ", "µ", regex=False)
    )

    report = []

    def apply_filter(data, condition, reason):

        before = len(data)

        data = data.loc[
            condition.fillna(False)
        ].copy()

        report.append({
            "cleaning_step": reason,
            "removed_rows": before - len(data),
            "remaining_rows": len(data)
        })

        return data

    # Remove missing essential values
    df = apply_filter(
        df,
        df[
            [
                "date",
                "station_id",
                "sensor_id",
                "city",
                "value"
            ]
        ].notna().all(axis=1),
        "Missing essential values"
    )

    # Keep only PM2.5 measurements
    df = apply_filter(
        df,
        df["parameter"] == "pm25",
        "Non-PM2.5 measurements"
    )

    # Keep standard concentration units
    df = apply_filter(
        df,
        df["unit"].isin(["µg/m³", "ug/m3"]),
        "Unsupported measurement units"
    )

    df["unit"] = "µg/m³"

    # Remove negative readings
    df = apply_filter(
        df,
        df["value"] >= 0,
        "Negative PM2.5 readings"
    )

    # Remove low or unknown coverage
    df = apply_filter(
        df,
        df["percent_coverage"].between(
            MIN_COVERAGE, 100
        ),
        "Insufficient data coverage"
    )

    # Remove explicitly flagged measurements
    flags = (
        df["has_flags"]
        .astype("string")
        .str.lower()
        .str.strip()
    )

    df = apply_filter(
        df,
        ~flags.isin(["true", "1", "yes"]),
        "Flagged measurements"
    )

    # Remove duplicate sensor-date records
    before = len(df)

    df = df.sort_values(
        "percent_coverage",
        ascending=False
    )

    df = df.drop_duplicates(
        subset=["sensor_id", "date"]
    )

    report.append({
        "cleaning_step": "Duplicate records",
        "removed_rows": before - len(df),
        "remaining_rows": len(df)
    })

    df = df.sort_values(
        ["city", "station_id", "date"]
    ).reset_index(drop=True)

    # Save cleaning report
    pd.DataFrame(report).to_csv(
        REPORT_FILE,
        index=False
    )

    if df.empty:
        print("ERROR: No valid records after cleaning.")
        print("Check the data quality report.")
        return

    # Save cleaned sensor-level dataset
    df.to_csv(OUTPUT_FILE, index=False)

    # Create station-level daily measurements
    daily = df.groupby(
        ["station_id", "city", "date"],
        as_index=False
    ).agg(
        pm25=("value", "mean"),
        sensor_count=("sensor_id", "nunique"),
        mean_coverage=("percent_coverage", "mean")
    )

    daily["pm25"] = daily["pm25"].round(2)

    daily = daily.sort_values(
        ["station_id", "date"]
    )

    daily.to_csv(DAILY_FILE, index=False)

    # Final summary
    print("\n" + "=" * 50)
    print("DATA CLEANING COMPLETED")
    print("=" * 50)

    print("Original rows:", original_rows)
    print("Cleaned rows:", len(df))
    print("Removed rows:", original_rows - len(df))
    print("Station-day records:", len(daily))

    print("Total cities:", df["city"].nunique())
    print("Total stations:", df["station_id"].nunique())
    print("Total sensors:", df["sensor_id"].nunique())

    print("\nDate range:")
    print("Start:", df["date"].min())
    print("End:", df["date"].max())

    print("\nCity-wise records:")
    print(df["city"].value_counts())

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nPM2.5 statistical summary:")
    print(df["value"].describe())

    print("\nCleaning report:")
    print(pd.DataFrame(report))

    print("\nDaily dataset preview:")
    print(daily.head(10))

    print("\nSaved files:")
    print(OUTPUT_FILE)
    print(DAILY_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
