# Feature engineering code


import pandas as pd
import numpy as np

from pathlib import Path

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data/processed/daily_measurements.csv"

OUTPUT_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "features.csv"

PREDICTION_FILE = OUTPUT_DIR / "prediction_features.csv"

REPORT_FILE = REPORT_DIR / "feature_engineering_report.csv"

LAG_DAYS = [1, 2, 3, 7, 14]

ROLLING_WINDOWS = [3, 7, 14]


# ==========================================
# FEATURE ENGINEERING
# ==========================================

def create_station_features(station_df):

    station_df = station_df.copy()

    station_df = station_df.sort_values("date")

    station_id = station_df["station_id"].iloc[0]
    city = station_df["city"].iloc[0]

    # Create continuous calendar dates
    # Missing dates remain NaN

    station_df = station_df.set_index("date")

    full_dates = pd.date_range(
        start=station_df.index.min(),
        end=station_df.index.max(),
        freq="D"
    )

    station_df = station_df.reindex(full_dates)

    station_df.index.name = "date"

    station_df["station_id"] = station_id
    station_df["city"] = city

    # --------------------------------------
    # 1. Lag features
    # --------------------------------------

    for lag in LAG_DAYS:

        station_df[f"lag_{lag}"] = (
            station_df["pm25"].shift(lag)
        )

    # --------------------------------------
    # 2. Rolling mean features
    # --------------------------------------

    for window in ROLLING_WINDOWS:

        station_df[f"rolling_mean_{window}"] = (
            station_df["pm25"]
            .rolling(
                window=window,
                min_periods=window
            )
            .mean()
        )

    # --------------------------------------
    # 3. Rolling standard deviation
    # --------------------------------------

    station_df["rolling_std_7"] = (
        station_df["pm25"]
        .rolling(7, min_periods=7)
        .std()
    )

    # --------------------------------------
    # 4. Rolling minimum and maximum
    # --------------------------------------

    station_df["rolling_min_7"] = (
        station_df["pm25"]
        .rolling(7, min_periods=7)
        .min()
    )

    station_df["rolling_max_7"] = (
        station_df["pm25"]
        .rolling(7, min_periods=7)
        .max()
    )

    # --------------------------------------
    # 5. Pollution change features
    # --------------------------------------

    station_df["pm25_change_1"] = (
        station_df["pm25"]
        - station_df["lag_1"]
    )

    station_df["pm25_change_7"] = (
        station_df["pm25"]
        - station_df["lag_7"]
    )

    # --------------------------------------
    # 6. Target variable
    # --------------------------------------

    # Predict the next calendar day's PM2.5

    station_df["target_pm25"] = (
        station_df["pm25"].shift(-1)
    )

    station_df = station_df.reset_index()

    station_df["target_date"] = (
        station_df["date"]
        + pd.Timedelta(days=1)
    )

    return station_df


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    if not INPUT_FILE.exists():

        print("ERROR: Cleaned dataset not found.")

        return

    print("=" * 60)
    print("FEATURE ENGINEERING STARTED")
    print("=" * 60)

    # Load cleaned dataset

    df = pd.read_csv(INPUT_FILE)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.normalize()

    df["pm25"] = pd.to_numeric(
        df["pm25"],
        errors="coerce"
    )

    df["pm25"] = df["pm25"].replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "date",
            "station_id",
            "city",
            "pm25"
        ]
    )

    df = df[df["pm25"] >= 0].copy()

    df = df.drop_duplicates(
        subset=["station_id", "date"]
    )

    if df.empty:

        print("ERROR: Dataset is empty.")

        return

    df = df.sort_values(
        ["station_id", "date"]
    )

    original_rows = len(df)

    print("\nOriginal dataset shape:", df.shape)

    print("Total stations:", df["station_id"].nunique())

    print("Total cities:", df["city"].nunique())

    # Generate features independently
    # for each monitoring station

    all_features = []

    total_stations = df["station_id"].nunique()

    for index, (station_id, group) in enumerate(
        df.groupby("station_id"),
        start=1
    ):

        print(
            f"Processing station "
            f"{index}/{total_stations}: {station_id}"
        )

        station_features = create_station_features(group)

        all_features.append(station_features)

    features = pd.concat(
        all_features,
        ignore_index=True
    )

    # --------------------------------------
    # 7. Calendar features
    # --------------------------------------

    features["year"] = (
        features["date"].dt.year
    )

    features["month"] = (
        features["date"].dt.month
    )

    features["day"] = (
        features["date"].dt.day
    )

    features["day_of_week"] = (
        features["date"].dt.dayofweek
    )

    features["day_of_year"] = (
        features["date"].dt.dayofyear
    )

    features["is_weekend"] = (
        features["day_of_week"] >= 5
    ).astype(int)

    # --------------------------------------
    # 8. Seasonal features
    # --------------------------------------

    season_mapping = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-Monsoon",
        11: "Post-Monsoon"
    }

    features["season"] = (
        features["month"].map(season_mapping)
    )

    # --------------------------------------
    # 9. Cyclical features
    # --------------------------------------

    features["month_sin"] = np.sin(
        2 * np.pi * (features["month"] - 1) / 12
    )

    features["month_cos"] = np.cos(
        2 * np.pi * (features["month"] - 1) / 12
    )

    features["weekday_sin"] = np.sin(
        2 * np.pi * features["day_of_week"] / 7
    )

    features["weekday_cos"] = np.cos(
        2 * np.pi * features["day_of_week"] / 7
    )

    # --------------------------------------
    # 10. Select model features
    # --------------------------------------

    feature_columns = [
        "pm25",
        "lag_1",
        "lag_2",
        "lag_3",
        "lag_7",
        "lag_14",
        "rolling_mean_3",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_std_7",
        "rolling_min_7",
        "rolling_max_7",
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
        "weekday_cos",
        "city",
        "season",
        "station_id"
    ]

    # Remove rows with incomplete input features

    valid_features = features.dropna(
        subset=feature_columns
    ).copy()

    # Save latest available feature row
    # for each station for future prediction

    latest = (
        valid_features
        .sort_values("date")
        .groupby("station_id")
        .tail(1)
    )

    prediction_columns = (
        ["date", "target_date"]
        + feature_columns
    )

    latest[prediction_columns].to_csv(
        PREDICTION_FILE,
        index=False
    )

    # Training data must have a known target

    training = valid_features.dropna(
        subset=["target_pm25"]
    ).copy()

    training = training.sort_values(
        ["date", "station_id"]
    ).reset_index(drop=True)

    if training.empty:

        print("ERROR: No valid training rows.")

        print(
            "Check missing dates and "
            "rolling window requirements."
        )

        return

    output_columns = (
        ["date", "target_date"]
        + feature_columns
        + ["target_pm25"]
    )

    training = training[output_columns]

    training.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # --------------------------------------
    # 11. Feature engineering report
    # --------------------------------------

    report = pd.DataFrame({
        "metric": [
            "Original station-day records",
            "Calendar-expanded records",
            "Rows with complete input features",
            "Final training records",
            "Total model features",
            "Total cities",
            "Total training stations",
            "Prediction feature rows",
            "Missing training values"
        ],

        "value": [
            original_rows,
            len(features),
            len(valid_features),
            len(training),
            len(feature_columns),
            training["city"].nunique(),
            training["station_id"].nunique(),
            len(latest),
            training.isnull().sum().sum()
        ]
    })

    report.to_csv(
        REPORT_FILE,
        index=False
    )

    # --------------------------------------
    # 12. Final output
    # --------------------------------------

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETED")
    print("=" * 60)

    print("\nOriginal rows:", original_rows)

    print("Final training rows:", len(training))

    print("Total model features:", len(feature_columns))

    print("Total columns:", len(training.columns))

    print("Total cities:", training["city"].nunique())

    print("Total stations:", training["station_id"].nunique())

    print("\nMissing values:")

    print(training.isnull().sum())

    print("\nTraining date range:")

    print(
        training["date"].min(),
        "to",
        training["date"].max()
    )

    print("\nTarget variable summary:")

    print(training["target_pm25"].describe())

    print("\nFeature dataset preview:")

    print(
        training[
            [
                "date",
                "city",
                "pm25",
                "lag_1",
                "rolling_mean_7",
                "target_pm25"
            ]
        ].head(10)
    )

    print("\nSaved files:")

    print(OUTPUT_FILE)

    print(PREDICTION_FILE)

    print(REPORT_FILE)


if __name__ == "__main__":
    main()



# Dataset verify
# python -c "import pandas as pd; df=pd.read_csv('data/processed/features.csv'); print('Shape:',df.shape); print('Missing values:',df.isnull().sum().sum()); print(df.groupby('city').size())"
