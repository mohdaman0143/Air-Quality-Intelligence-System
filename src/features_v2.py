
from pathlib import Path
import pandas as pd
import numpy as np

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/processed/pollution_weather_merged.csv"
)

FEATURE_FILE = (
    ROOT / "data/processed/features_v2.csv"
)

PREDICTION_FILE = (
    ROOT / "data/processed/prediction_features_v2.csv"
)

REPORT_FILE = (
    ROOT / "reports/feature_engineering_v2_report.csv"
)

FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

WEATHER_FEATURES = [
    "temperature_mean",
    "temperature_max",
    "temperature_min",
    "humidity_mean",
    "rainfall",
    "wind_speed_mean",
    "wind_speed_max",
    "surface_pressure",
    "wind_direction_sin",
    "wind_direction_cos"
]

CATEGORICAL_FEATURES = [
    "station_id",
    "city",
    "season"
]

# ==========================================
# LOAD DATA
# ==========================================

def load_data():

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    ).dt.normalize()

    df["station_id"] = df["station_id"].astype(str)

    df = df.sort_values(
        ["station_id", "date"]
    )

    if df.duplicated(["station_id", "date"]).any():
        raise ValueError("Duplicate station-date records.")

    return df


# ==========================================
# SEASON CLASSIFICATION
# ==========================================

def get_season(month):

    if month in [12, 1, 2]:
        return "Winter"

    elif month in [3, 4, 5]:
        return "Summer"

    elif month in [6, 7, 8, 9]:
        return "Monsoon"

    return "Post-Monsoon"


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def create_station_features(group):

    station_id = group["station_id"].iloc[0]
    city = group["city"].iloc[0]

    group = group.sort_values("date")

    # Reindex to actual calendar days

    group = group.set_index("date").asfreq("D")

    group["station_id"] = station_id
    group["city"] = city

    group = group.reset_index()

    # --------------------------------------
    # PM2.5 LAG FEATURES
    # --------------------------------------

    for lag in [1, 2, 3, 7, 14]:

        group[f"pm25_lag_{lag}"] = (
            group["pm25"].shift(lag)
        )

    # --------------------------------------
    # PM2.5 ROLLING FEATURES
    # --------------------------------------

    for window in [3, 7, 14]:

        group[f"pm25_rolling_mean_{window}"] = (
            group["pm25"]
            .rolling(window, min_periods=window)
            .mean()
        )

    group["pm25_rolling_std_7"] = (
        group["pm25"].rolling(7).std()
    )

    group["pm25_rolling_min_7"] = (
        group["pm25"].rolling(7).min()
    )

    group["pm25_rolling_max_7"] = (
        group["pm25"].rolling(7).max()
    )

    group["pm25_change_1"] = (
        group["pm25"].diff(1)
    )

    group["pm25_change_7"] = (
        group["pm25"].diff(7)
    )

    # --------------------------------------
    # WEATHER FEATURES
    # --------------------------------------

    group["temperature_range"] = (
        group["temperature_max"]
        - group["temperature_min"]
    )

    group["temperature_rolling_3"] = (
        group["temperature_mean"]
        .rolling(3).mean()
    )

    group["humidity_rolling_3"] = (
        group["humidity_mean"]
        .rolling(3).mean()
    )

    group["wind_speed_rolling_3"] = (
        group["wind_speed_mean"]
        .rolling(3).mean()
    )

    group["rainfall_rolling_7"] = (
        group["rainfall"]
        .rolling(7).sum()
    )

    group["pressure_change_1"] = (
        group["surface_pressure"].diff()
    )

    group["temperature_change_1"] = (
        group["temperature_mean"].diff()
    )

    group["rainy_day"] = np.where(
        group["rainfall"].isna(),
        np.nan,
        (group["rainfall"] > 0).astype(int)
    )

    # --------------------------------------
    # INTERACTION FEATURES
    # --------------------------------------

    group["temperature_humidity"] = (
        group["temperature_mean"]
        * group["humidity_mean"]
    )

    group["pm25_wind_interaction"] = (
        group["pm25"]
        * group["wind_speed_mean"]
    )

    group["pm25_humidity_interaction"] = (
        group["pm25"]
        * group["humidity_mean"]
    )

    # --------------------------------------
    # CALENDAR FEATURES
    # --------------------------------------

    group["year"] = group["date"].dt.year
    group["month"] = group["date"].dt.month
    group["day"] = group["date"].dt.day
    group["day_of_week"] = group["date"].dt.dayofweek
    group["day_of_year"] = group["date"].dt.dayofyear

    group["is_weekend"] = (
        group["day_of_week"] >= 5
    ).astype(int)

    group["season"] = group["month"].apply(
        get_season
    )

    group["month_sin"] = np.sin(
        2 * np.pi * (group["month"] - 1) / 12
    )

    group["month_cos"] = np.cos(
        2 * np.pi * (group["month"] - 1) / 12
    )

    group["weekday_sin"] = np.sin(
        2 * np.pi * group["day_of_week"] / 7
    )

    group["weekday_cos"] = np.cos(
        2 * np.pi * group["day_of_week"] / 7
    )

    # --------------------------------------
    # NEXT-DAY TARGET
    # --------------------------------------

    group["target_pm25"] = (
        group["pm25"].shift(-1)
    )

    group["target_date"] = (
        group["date"] + pd.Timedelta(days=1)
    )

    return group


# ==========================================
# SELECT MODEL FEATURES
# ==========================================

def get_feature_columns():

    return CATEGORICAL_FEATURES + [

        "pm25",

        "pm25_lag_1",
        "pm25_lag_2",
        "pm25_lag_3",
        "pm25_lag_7",
        "pm25_lag_14",

        "pm25_rolling_mean_3",
        "pm25_rolling_mean_7",
        "pm25_rolling_mean_14",

        "pm25_rolling_std_7",
        "pm25_rolling_min_7",
        "pm25_rolling_max_7",

        "pm25_change_1",
        "pm25_change_7",

        "year",
        "month",
        "day",
        "day_of_week",
        "day_of_year",
        "is_weekend",

        "month_sin",
        "month_cos",
        "weekday_sin",
        "weekday_cos"

    ] + WEATHER_FEATURES + [

        "temperature_range",
        "temperature_rolling_3",
        "humidity_rolling_3",
        "wind_speed_rolling_3",
        "rainfall_rolling_7",
        "pressure_change_1",
        "temperature_change_1",
        "rainy_day",

        "temperature_humidity",
        "pm25_wind_interaction",
        "pm25_humidity_interaction"
    ]


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("AIR QUALITY INTELLIGENCE SYSTEM V2.0")
    print("ADVANCED FEATURE ENGINEERING")
    print("=" * 65)

    df = load_data()

    print(f"Original records: {len(df)}")
    print(f"Total cities: {df['city'].nunique()}")
    print(f"Total stations: {df['station_id'].nunique()}")

    all_features = []

    for station_id, group in df.groupby("station_id"):

        station_features = create_station_features(
            group
        )

        all_features.append(station_features)

    if not all_features:
        raise ValueError("No station data available.")

    features = pd.concat(
        all_features,
        ignore_index=True
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    feature_columns = get_feature_columns()

    output_columns = (
        ["date", "target_date"]
        + feature_columns
        + ["target_pm25"]
    )

    # --------------------------------------
    # TRAINING DATASET
    # --------------------------------------

    training = features.dropna(
        subset=feature_columns + ["target_pm25"]
    ).copy()

    training = training[output_columns]

    training = training.sort_values(
        ["target_date", "station_id"]
    )

    if training.empty:
        raise ValueError(
            "No complete training records. "
            "Check missing weather and PM2.5 values."
        )

    # --------------------------------------
    # PREDICTION DATASET
    # --------------------------------------

    # Select the latest observed day per station
    # before checking feature completeness.

    latest = (
        features.dropna(subset=["pm25"])
        .sort_values("date")
        .groupby("station_id")
        .tail(1)
    )

    prediction = latest.dropna(
        subset=feature_columns
    ).copy()

    prediction = prediction[
        ["date", "target_date"] + feature_columns
    ]

    # --------------------------------------
    # SAVE FILES
    # --------------------------------------

    training.to_csv(
        FEATURE_FILE,
        index=False
    )

    prediction.to_csv(
        PREDICTION_FILE,
        index=False
    )

    report = pd.DataFrame({

        "feature": feature_columns,

        "missing_before_filter": [
            features[col].isna().sum()
            for col in feature_columns
        ],

        "missing_after_filter": [
            training[col].isna().sum()
            for col in feature_columns
        ],

        "data_type": [
            str(training[col].dtype)
            for col in feature_columns
        ]

    })

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    # --------------------------------------
    # FINAL SUMMARY
    # --------------------------------------

    print("\nFEATURE ENGINEERING SUMMARY")
    print("-" * 50)

    print(f"Total model features: {len(feature_columns)}")
    print(f"Training records: {len(training)}")
    print(f"Training columns: {len(training.columns)}")
    print(f"Prediction records: {len(prediction)}")

    print(
        "Stations excluded from prediction:",
        len(latest) - len(prediction)
    )

    print(
        "Missing values:",
        training.isnull().sum().sum()
    )

    print(
        "Target start date:",
        training["target_date"].min()
    )

    print(
        "Target end date:",
        training["target_date"].max()
    )

    print("\nTRAINING RECORDS BY CITY:")

    print(training.groupby("city").size())

    print("\nFEATURE LIST:")

    for i, column in enumerate(feature_columns, 1):
        print(f"{i}. {column}")

    print("\nSAVED FILES:")

    print(FEATURE_FILE)
    print(PREDICTION_FILE)
    print(REPORT_FILE)

    print("\n" + "=" * 65)
    print("ADVANCED FEATURE ENGINEERING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
