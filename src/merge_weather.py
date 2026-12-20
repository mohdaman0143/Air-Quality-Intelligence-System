
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

POLLUTION_FILE = (
    ROOT / "data/processed/daily_measurements.csv"
)

WEATHER_FILE = (
    ROOT / "data/raw/weather_history.csv"
)

CLEAN_WEATHER_FILE = (
    ROOT / "data/processed/clean_weather.csv"
)

MERGED_FILE = (
    ROOT / "data/processed/pollution_weather_merged.csv"
)

REPORT_FILE = (
    ROOT / "reports/weather_merge_report.csv"
)

MERGED_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

WEATHER_COLUMNS = [
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "humidity_mean",
    "rainfall",
    "wind_speed_mean",
    "wind_speed_max",
    "wind_direction",
    "surface_pressure"
]

# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    pollution = pd.read_csv(POLLUTION_FILE)
    weather = pd.read_csv(WEATHER_FILE)

    print(f"Pollution records: {len(pollution)}")
    print(f"Weather records: {len(weather)}")

    return pollution, weather


# ==========================================
# STANDARDIZE COMMON COLUMNS
# ==========================================

def standardize_data(df):

    df = df.copy()

    df["city"] = (
        df["city"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.normalize()

    df = df.dropna(subset=["city", "date"])
    df = df[df["city"] != ""]

    return df


# ==========================================
# CLEAN WEATHER DATA
# ==========================================

def clean_weather(weather):

    weather = standardize_data(weather)

    for column in WEATHER_COLUMNS:

        weather[column] = pd.to_numeric(
            weather[column],
            errors="coerce"
        )

    weather[WEATHER_COLUMNS] = (
        weather[WEATHER_COLUMNS]
        .replace([np.inf, -np.inf], np.nan)
    )

    # Invalid humidity values

    weather.loc[
        ~weather["humidity_mean"].between(0, 100),
        "humidity_mean"
    ] = np.nan

    # Invalid negative measurements

    for column in [
        "rainfall",
        "wind_speed_mean",
        "wind_speed_max"
    ]:

        weather.loc[
            weather[column] < 0,
            column
        ] = np.nan

    weather.loc[
        ~weather["wind_direction"].between(0, 360),
        "wind_direction"
    ] = np.nan

    weather.loc[
        weather["surface_pressure"] <= 0,
        "surface_pressure"
    ] = np.nan

    # Remove duplicate city-date records

    weather = weather.drop_duplicates()

    if weather.duplicated(["city", "date"]).any():
        raise ValueError(
            "Conflicting weather records found "
            "for the same city and date."
        )

    weather = weather.sort_values(
        ["city", "date"]
    ).reset_index(drop=True)

    # Cyclical wind direction features

    radians = np.deg2rad(
        weather["wind_direction"]
    )

    weather["wind_direction_sin"] = np.sin(radians)
    weather["wind_direction_cos"] = np.cos(radians)

    weather.to_csv(
        CLEAN_WEATHER_FILE,
        index=False
    )

    return weather


# ==========================================
# CLEAN POLLUTION DATA
# ==========================================

def clean_pollution(pollution):

    pollution = standardize_data(pollution)

    pollution["pm25"] = pd.to_numeric(
        pollution["pm25"],
        errors="coerce"
    )

    pollution = pollution.replace(
        {"pm25": {np.inf: np.nan, -np.inf: np.nan}}
    )

    pollution = pollution.dropna(
        subset=["pm25", "station_id"]
    )

    pollution = pollution[
        pollution["pm25"] >= 0
    ]

    pollution = pollution.drop_duplicates()

    if pollution.duplicated(
        ["station_id", "date"]
    ).any():

        raise ValueError(
            "Duplicate station-date records found."
        )

    return pollution


# ==========================================
# MERGE POLLUTION AND WEATHER
# ==========================================

def merge_data(pollution, weather):

    selected_columns = [
        "city",
        "date"
    ] + WEATHER_COLUMNS + [
        "wind_direction_sin",
        "wind_direction_cos"
    ]

    merged = pollution.merge(
        weather[selected_columns],
        on=["city", "date"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    matched = merged["_merge"].eq("both").sum()

    unmatched = merged["_merge"].eq(
        "left_only"
    ).sum()

    match_rate = (
        matched / len(merged) * 100
        if len(merged) else 0
    )

    print("\nMERGING RESULTS")
    print("-" * 50)

    print(f"Matched records: {matched}")
    print(f"Unmatched records: {unmatched}")
    print(f"Match rate: {match_rate:.2f}%")

    merged["weather_matched"] = (
        merged["_merge"] == "both"
    )

    merged = merged.drop(columns=["_merge"])

    merged = merged.sort_values(
        ["station_id", "date"]
    ).reset_index(drop=True)

    return merged, match_rate


# ==========================================
# GENERATE DATA QUALITY REPORT
# ==========================================

def generate_report(merged):

    report = pd.DataFrame({

        "column": merged.columns,

        "missing_values": (
            merged.isnull().sum().values
        ),

        "missing_percentage": (
            merged.isnull().mean().values * 100
        ).round(2)

    })

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    return report


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("WEATHER CLEANING AND DATASET MERGING")
    print("=" * 65)

    pollution, weather = load_data()

    pollution = clean_pollution(pollution)
    weather = clean_weather(weather)

    if pollution.empty or weather.empty:
        raise ValueError("Input dataset is empty.")

    print("\nClean pollution records:", len(pollution))
    print("Clean weather records:", len(weather))

    merged, match_rate = merge_data(
        pollution,
        weather
    )

    if match_rate == 0:
        raise ValueError(
            "No matching city-date records found."
        )

    merged.to_csv(
        MERGED_FILE,
        index=False
    )

    report = generate_report(merged)

    print("\nDATA QUALITY REPORT")
    print("-" * 50)

    print(report.to_string(index=False))

    print("\nFINAL DATASET")
    print("-" * 50)

    print(f"Total Records: {len(merged)}")
    print(f"Total Columns: {len(merged.columns)}")
    print(f"Total Cities: {merged['city'].nunique()}")
    print(f"Total Stations: {merged['station_id'].nunique()}")

    print(f"Start Date: {merged['date'].min()}")
    print(f"End Date: {merged['date'].max()}")

    print("\nCITY-WISE WEATHER MATCH RATE (%)")

    print(
        merged.groupby("city")["weather_matched"]
        .mean()
        .mul(100)
        .round(2)
    )

    print("\nSample Data:")
    print(merged.head().to_string())

    print("\nSaved Files:")

    print(CLEAN_WEATHER_FILE)
    print(MERGED_FILE)
    print(REPORT_FILE)

    print("\n" + "=" * 65)
    print("WEATHER DATASET MERGING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
