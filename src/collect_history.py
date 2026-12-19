
import os
import time
import requests
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Project configuration
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

API_KEY = os.getenv("OPENAQ_API_KEY")

BASE_URL = "https://api.openaq.org/v3"

START_DATE = "2024-01-01"
END_DATE = "2026-11-30"

# First run with 5 sensors for testing.
# Change to None for all eligible sensors.
TEST_LIMIT = None

RAW_DIR = ROOT / "data" / "raw"

SENSOR_FILE = RAW_DIR / "openaq_pm25_sensors.csv"
LOCATION_FILE = RAW_DIR / "openaq_locations.csv"
OUTPUT_FILE = RAW_DIR / "pm25_daily_history.csv"

COLUMNS = [
    "date",
    "station_id",
    "sensor_id",
    "station_name",
    "city",
    "parameter",
    "value",
    "unit",
    "percent_coverage",
    "has_flags"
]

# API session and retry handling
session = requests.Session()

session.headers.update({
    "X-API-Key": API_KEY or ""
})

retry = Retry(
    total=5,
    backoff_factor=2,
    status_forcelist=[408, 429, 500, 502, 503, 504],
    allowed_methods=["GET"],
    respect_retry_after_header=True
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=retry)
)


def get_daily_data(sensor_id, start_date, end_date):

    records = []
    page = 1

    while True:

        response = session.get(
            f"{BASE_URL}/sensors/{sensor_id}/days",
            params={
                "date_from": start_date,
                "date_to": end_date,
                "limit": 1000,
                "page": page
            },
            timeout=90
        )

        response.raise_for_status()

        data = response.json()
        results = data.get("results", [])

        records.extend(results)

        time.sleep(1)

        if len(results) < 1000:
            break

        page += 1

    return records


def main():

    if not API_KEY:
        print("ERROR: API Key not found.")
        return

    if not SENSOR_FILE.exists():
        print("ERROR: Sensor CSV not found.")
        return

    if not LOCATION_FILE.exists():
        print("ERROR: Location CSV not found.")
        return

    sensors = pd.read_csv(SENSOR_FILE)
    locations = pd.read_csv(LOCATION_FILE)

    # Merge city information
    city_mapping = locations[
        ["id", "matched_city"]
    ].drop_duplicates("id")

    sensors = sensors.merge(
        city_mapping,
        left_on="location_id",
        right_on="id",
        how="left"
    )

    # Convert sensor timestamps
    sensors["first_reading"] = pd.to_datetime(
        sensors["first_reading"],
        errors="coerce",
        utc=True
    )

    sensors["last_reading"] = pd.to_datetime(
        sensors["last_reading"],
        errors="coerce",
        utc=True
    )

    start = pd.Timestamp(START_DATE, tz="UTC")
    end = pd.Timestamp(END_DATE, tz="UTC") + pd.Timedelta(days=1)

    # Skip sensors outside the requested date range
    sensors = sensors[
        (
            sensors["last_reading"].isna()
            | (sensors["last_reading"] >= start)
        )
        &
        (
            sensors["first_reading"].isna()
            | (sensors["first_reading"] < end)
        )
    ].copy()

    sensors = sensors.drop_duplicates("sensor_id")

    print("Eligible sensors:", len(sensors))

    if TEST_LIMIT is not None:
        sensors = sensors.head(TEST_LIMIT)

    sensors = sensors.reset_index(drop=True)

    print("Sensors to process:", len(sensors))
    print("Collecting historical PM2.5 data...\n")

    all_records = []
    failed_requests = []

    for index, sensor in sensors.iterrows():

        sensor_id = int(sensor["sensor_id"])
        station_id = int(sensor["location_id"])

        city = sensor["matched_city"]
        station_name = sensor["location_name"]

        print(
            f"[{index + 1}/{len(sensors)}] "
            f"{city} | Sensor: {sensor_id}"
        )

        sensor_records = []

        # Collect one year at a time
        for year in range(2024, 2027):

            date_from = max(
                START_DATE,
                f"{year}-01-01"
            )

            date_to = min(
                END_DATE,
                f"{year}-12-31"
            )

            if date_from > date_to:
                continue

            try:

                records = get_daily_data(
                    sensor_id,
                    date_from,
                    date_to
                )

                for record in records:

                    period = record.get("period") or {}

                    date_info = (
                        period.get("datetimeFrom") or {}
                    )

                    local_date = date_info.get("local")

                    if not local_date:
                        continue

                    date = local_date[:10]

                    if not START_DATE <= date <= END_DATE:
                        continue

                    parameter = record.get("parameter") or {}
                    coverage = record.get("coverage") or {}
                    flags = record.get("flagInfo") or {}

                    sensor_records.append({
                        "date": date,
                        "station_id": station_id,
                        "sensor_id": sensor_id,
                        "station_name": station_name,
                        "city": city,
                        "parameter": parameter.get(
                            "name", "pm25"
                        ),
                        "value": record.get("value"),
                        "unit": parameter.get(
                            "units", sensor["unit"]
                        ),
                        "percent_coverage": coverage.get(
                            "percentCoverage"
                        ),
                        "has_flags": flags.get("hasFlags")
                    })

                print(f"  {year}: {len(records)} records")

            except requests.exceptions.RequestException as e:

                print(f"  Error in {year}: {e}")

                failed_requests.append({
                    "sensor_id": sensor_id,
                    "year": year,
                    "error": str(e)
                })

        all_records.extend(sensor_records)

        # Save progress after each sensor
        if all_records:

            df = pd.DataFrame(
                all_records,
                columns=COLUMNS
            )

            df = df.drop_duplicates(
                subset=["sensor_id", "date"]
            )

            df = df.sort_values(
                ["city", "station_id", "sensor_id", "date"]
            )

            df.to_csv(OUTPUT_FILE, index=False)

        print(f"  Total collected: {len(all_records)}\n")

    if failed_requests:

        pd.DataFrame(failed_requests).to_csv(
            RAW_DIR / "failed_history_requests.csv",
            index=False
        )

    if not all_records:
        print("WARNING: No historical data collected.")
        return

    df = pd.read_csv(OUTPUT_FILE)

    print("=" * 50)
    print("HISTORICAL DATA COLLECTION FINISHED")
    print("=" * 50)

    print("Total records:", len(df))
    print("Total stations:", df["station_id"].nunique())
    print("Total sensors:", df["sensor_id"].nunique())
    print("Total cities:", df["city"].nunique())
    print("Failed requests:", len(failed_requests))

    print("\nCity-wise records:")
    print(df["city"].value_counts())

    print("\nDataset preview:")
    print(df.head(10))

    print("\nSaved file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
