
import os
import time
import requests
import pandas as pd
import numpy as np

from pathlib import Path
from dotenv import load_dotenv

# Project root
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

API_KEY = os.getenv("OPENAQ_API_KEY")

BASE_URL = "https://api.openaq.org/v3"

HEADERS = {
    "X-API-Key": API_KEY
}

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Target cities: latitude and longitude
CITIES = {
    "Delhi": (28.6139, 77.2090),
    "Agra": (27.1767, 78.0081),
    "Mathura": (27.4924, 77.6737),
    "Lucknow": (26.8467, 80.9462),
    "Jaipur": (26.9124, 75.7873)
}

RADIUS_KM = 30


# Collect Indian monitoring locations
def get_locations():

    all_locations = []
    page = 1

    while True:

        response = requests.get(
            f"{BASE_URL}/locations",
            headers=HEADERS,
            params={
                "iso": "IN",
                "limit": 1000,
                "page": page
            },
            timeout=60
        )

        response.raise_for_status()

        data = response.json()
        results = data.get("results", [])

        if not results:
            break

        all_locations.extend(results)

        print(f"Locations page {page}: {len(results)}")

        if len(results) < 1000:
            break

        page += 1
        time.sleep(1)

    return pd.json_normalize(all_locations)


# Calculate distance between two coordinates
def calculate_distance(lat1, lon1, lat2, lon2):

    earth_radius = 6371

    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    return earth_radius * 2 * np.arcsin(np.sqrt(a))


# Filter locations using coordinates
def filter_cities(df):

    df = df.copy()

    df["coordinates.latitude"] = pd.to_numeric(
        df["coordinates.latitude"],
        errors="coerce"
    )

    df["coordinates.longitude"] = pd.to_numeric(
        df["coordinates.longitude"],
        errors="coerce"
    )

    df = df.dropna(
        subset=[
            "coordinates.latitude",
            "coordinates.longitude"
        ]
    )

    selected_locations = []

    for city, (lat, lon) in CITIES.items():

        distance = calculate_distance(
            lat,
            lon,
            df["coordinates.latitude"],
            df["coordinates.longitude"]
        )

        city_df = df[distance <= RADIUS_KM].copy()

        city_df["matched_city"] = city
        city_df["distance_km"] = distance.loc[city_df.index]

        selected_locations.append(city_df)

        print(f"{city}: {len(city_df)} locations")

    result = pd.concat(
        selected_locations,
        ignore_index=True
    )

    result = result.sort_values("distance_km")

    result = result.drop_duplicates(
        subset=["id"]
    )

    return result


# Main function
def main():

    if not API_KEY:
        print("ERROR: API Key not found in .env")
        return

    print("Collecting Indian monitoring locations...")

    locations = get_locations()

    print("\nTotal Indian locations:", len(locations))

    if locations.empty:
        print("ERROR: No locations received from API.")
        return

    # Save complete Indian locations data
    locations.to_csv(
        RAW_DIR / "all_india_locations.csv",
        index=False
    )

    print("\nFiltering target cities...\n")

    selected = filter_cities(locations)

    selected.to_csv(
        RAW_DIR / "openaq_locations.csv",
        index=False
    )

    print("\nSelected city locations:", len(selected))

    if selected.empty:
        print("WARNING: No stations within selected radius.")
        return

    print("\nCity-wise location count:")

    print(selected["matched_city"].value_counts())

    print("\nLocation collection completed!")

    print("\nPreview:")

    print(
        selected[
            ["id", "name", "matched_city", "distance_km"]
        ].head(10)
    )


if __name__ == "__main__":
    main()
