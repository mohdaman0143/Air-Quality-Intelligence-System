
from pathlib import Path
import time
import requests
import pandas as pd

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/processed/daily_measurements.csv"
)

OUTPUT_FILE = (
    ROOT / "data/raw/weather_history.csv"
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

# ==========================================
# API CONFIGURATION
# ==========================================

API_URL = "https://archive-api.open-meteo.com/v1/archive"

CITIES = {
    "Delhi": (28.6139, 77.2090),
    "Agra": (27.1767, 78.0081),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Mathura": (27.4924, 77.6737)
}

WEATHER_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "wind_speed_10m_max",
    "wind_direction_10m_dominant",
    "surface_pressure_mean"
]

# ==========================================
# READ EXISTING POLLUTION DATA
# ==========================================

def get_date_range():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    df = df.dropna(subset=["date"])

    if df.empty:
        raise ValueError("No valid pollution dates found.")

    start_date = df["date"].min().strftime("%Y-%m-%d")
    end_date = df["date"].max().strftime("%Y-%m-%d")

    return start_date, end_date


# ==========================================
# FETCH WEATHER DATA
# ==========================================

def fetch_weather(city, latitude, longitude,
                  start_date, end_date):

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "Asia/Kolkata"
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=90
    )

    response.raise_for_status()

    result = response.json()

    if "daily" not in result:
        raise ValueError(f"No weather data for {city}")

    df = pd.DataFrame(result["daily"])

    df = df.rename(columns={
        "time": "date",
        "temperature_2m_mean": "temperature_mean",
        "temperature_2m_max": "temperature_max",
        "temperature_2m_min": "temperature_min",
        "relative_humidity_2m_mean": "humidity_mean",
        "precipitation_sum": "rainfall",
        "wind_speed_10m_mean": "wind_speed_mean",
        "wind_speed_10m_max": "wind_speed_max",
        "wind_direction_10m_dominant": "wind_direction",
        "surface_pressure_mean": "surface_pressure"
    })

    df.insert(0, "city", city)

    df["latitude"] = latitude
    df["longitude"] = longitude

    return df


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM - WEATHER DATA")
    print("=" * 65)

    start_date, end_date = get_date_range()

    print(f"Start Date: {start_date}")
    print(f"End Date:   {end_date}")

    all_weather = []
    failed_cities = []

    for city, coordinates in CITIES.items():

        print(f"\nCollecting weather data: {city}")

        try:

            latitude, longitude = coordinates

            df = fetch_weather(
                city,
                latitude,
                longitude,
                start_date,
                end_date
            )

            all_weather.append(df)

            print(f"Success: {len(df)} records")

        except Exception as error:

            failed_cities.append(city)

            print(f"Failed: {city}")
            print(error)

        time.sleep(2)

    if failed_cities:
        raise RuntimeError(
            f"Collection incomplete: {failed_cities}. "
            "Output not overwritten. Retry collection."
        )

    if not all_weather:
        raise RuntimeError("No weather data collected.")

    weather = pd.concat(
        all_weather,
        ignore_index=True
    )

    weather["date"] = pd.to_datetime(
        weather["date"]
    )

    weather = weather.drop_duplicates(
        subset=["city", "date"]
    )

    weather = weather.sort_values(
        ["city", "date"]
    )

    weather.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("WEATHER DATA COLLECTION COMPLETED")
    print("=" * 65)

    print(f"Total Records: {len(weather)}")
    print(f"Total Cities: {weather['city'].nunique()}")
    print(f"Total Columns: {len(weather.columns)}")

    print("\nMissing Values:")
    print(weather.isnull().sum())

    print("\nSample Data:")
    print(weather.head())

    print(f"\nSaved File: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
