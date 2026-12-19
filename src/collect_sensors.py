
import os
import time
import requests
import pandas as pd

from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")

BASE_URL = "https://api.openaq.org/v3"

HEADERS = {
    "X-API-Key": API_KEY
}

ROOT = Path(__file__).resolve().parents[1]

LOCATION_FILE = ROOT / "data" / "raw" / "openaq_locations.csv"
OUTPUT_FILE = ROOT / "data" / "raw" / "openaq_pm25_sensors.csv"


def get_api_data(endpoint, params=None):
    """Fetch data from OpenAQ API with basic retry handling."""

    url = f"{BASE_URL}{endpoint}"

    for attempt in range(4):
        response = requests.get(
            url,
            headers=HEADERS,
            params=params,
            timeout=30
        )

        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(2 ** attempt)
            continue

        response.raise_for_status()
        return response.json()

    raise Exception(f"API request failed after retries: {url}")


def get_sensors(location_id):
    """Get all sensors for one monitoring location."""

    sensors = []
    page = 1

    while True:
        data = get_api_data(
            f"/locations/{location_id}/sensors",
            params={"limit": 100, "page": page}
        )

        results = data.get("results", [])

        if not results:
            break

        sensors.extend(results)

        if len(results) < 100:
            break

        page += 1

    return sensors


def main():

    if not API_KEY:
        print("ERROR: OPENAQ_API_KEY not found in .env")
        return

    if not LOCATION_FILE.exists():
        print("ERROR: Location CSV file not found!")
        return

    locations = pd.read_csv(LOCATION_FILE)

    if "id" not in locations.columns:
        print("ERROR: CSV must contain an 'id' column.")
        print("Available columns:", locations.columns.tolist())
        return

    print("Total locations:", len(locations))

    all_sensors = []

    for index, location in locations.iterrows():

        location_id = int(location["id"])
        location_name = location.get("name", "Unknown")
        locality = location.get("locality", "")

        print(
            f"Checking {index + 1}/{len(locations)}: "
            f"{location_name}"
        )

        try:
            sensors = get_sensors(location_id)

            for sensor in sensors:

                parameter = sensor.get("parameter") or {}

                parameter_name = str(
                    parameter.get("name", "")
                ).lower().replace(".", "")

                if parameter_name != "pm25":
                    continue

                all_sensors.append({
                    "location_id": location_id,
                    "location_name": location_name,
                    "locality": locality,
                    "sensor_id": sensor.get("id"),
                    "parameter": parameter.get("name"),
                    "unit": parameter.get("units"),
                    "first_reading": (
                        sensor.get("datetimeFirst") or {}
                    ).get("utc"),
                    "last_reading": (
                        sensor.get("datetimeLast") or {}
                    ).get("utc")
                })

            time.sleep(0.2)

        except requests.exceptions.HTTPError as error:
            print(f"API error for location {location_id}: {error}")

        except Exception as error:
            print(f"Error for location {location_id}: {error}")

    if all_sensors:
        df = pd.DataFrame(all_sensors)
        df = df.drop_duplicates(subset=["sensor_id"])

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUTPUT_FILE, index=False)

        print("\nPM2.5 sensor collection completed!")
        print("Total PM2.5 sensors:", len(df))
        print("Saved file:", OUTPUT_FILE)

        print("\nPreview:")
        print(df.head())

    else:
        print("\nNo PM2.5 sensors found.")
        print("Please check the location CSV and API response.")


if __name__ == "__main__":
    main()
